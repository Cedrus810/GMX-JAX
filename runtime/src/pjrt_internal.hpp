#pragma once
#include "gmx_nnpot_aot.h"
#include "pjrt_c_api.h"
#include <dlfcn.h>
#include <openssl/evp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
#define ARGS(op, a) PJRT_##op##_Args a{}; a.struct_size = PJRT_##op##_Args_STRUCT_SIZE
#define CALL(op, a) check(api->PJRT_##op(&a), #op)
const PJRT_Api* api;
thread_local char last[2048];
void require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
}
void discard(PJRT_Error* e) {
    if (e) {
        ARGS(Error_Destroy, d);
        d.error = e;
        api->PJRT_Error_Destroy(&d);
    }
}
void check(PJRT_Error* e, const char* op) {
    if (!e) return;
    std::unique_ptr<PJRT_Error, decltype(&discard)> owned(e, discard);
    ARGS(Error_Message, m);
    m.error = e;
    api->PJRT_Error_Message(&m);
    throw std::runtime_error(std::string(op)+": "+std::string(m.message,m.message_size));
}
#define OWNER(type,field) struct type##Free { void operator()(PJRT_##type* p) const { \
    ARGS(type##_Destroy,d); d.field=p; discard(api->PJRT_##type##_Destroy(&d)); }}; \
    using type = std::unique_ptr<PJRT_##type,type##Free>
OWNER(Client,client);
OWNER(LoadedExecutable,executable);
OWNER(Executable,executable);
OWNER(Event,event);
OWNER(Buffer,buffer);

using Hash = std::array<unsigned char,32>;
Hash sha(const void* data, size_t n) {
    Hash out{};
    if (!EVP_Digest(data,n,out.data(),nullptr,EVP_sha256(),nullptr))
        throw std::runtime_error("SHA256 failure");
    return out;
}
Hash fileHash(const char* path) {
    std::ifstream f(path,std::ios::binary);
    require(f.good(),"cannot open plugin");
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(ctx && EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr),"digest init failed");
    char block[65536];
    while (f.read(block,sizeof block) || f.gcount())
        require(EVP_DigestUpdate(ctx.get(),block,f.gcount()),"digest update failed");
    Hash out{};
    require(f.eof() && EVP_DigestFinal_ex(ctx.get(),out.data(),nullptr),"plugin read failed");
    return out;
}

// One trusted plugin per process. Keep its DSO mapped while XLA workers exist.
Hash initialize(const char* path) {
    static std::mutex mutex;
    static std::string selected;
    static Hash digest;
    std::lock_guard<std::mutex> lock(mutex);
    require(path && path[0]=='/',"absolute plugin path required");
    if (!selected.empty()) {
        require(selected==path,"cannot switch plugins in one process");
        return digest;
    }
    digest=fileHash(path);
    void* lib=dlopen(path,RTLD_NOW|RTLD_LOCAL);
    if (!lib) throw std::runtime_error(dlerror());
    auto get=reinterpret_cast<const PJRT_Api*(*)()>(dlsym(lib,"GetPjrtApi"));
    if (!get) throw std::runtime_error("missing GetPjrtApi");
    api=get();
    require(api && api->struct_size >= PJRT_Api_STRUCT_SIZE &&
            api->pjrt_api_version.major_version==0 &&
            (api->pjrt_api_version.minor_version==117 || api->pjrt_api_version.minor_version==118),
            "unsupported PJRT ABI (expected 0.117 or 0.118)");
    ARGS(Plugin_Initialize,init);
    CALL(Plugin_Initialize,init);
    selected=path;
    return digest;
}

struct Session {
    Client client;
    PJRT_Device* device{};
    std::string kind;
    Hash plugin;
    // on_demand: grow GPU memory as needed instead of reserving most of the card,
    // because GROMACS allocates on the same device.
    Session(const char* path,const char* target,bool on_demand=false):plugin(initialize(path)) {
        ARGS(Client_Create,c);
        PJRT_NamedValue option{};
        option.struct_size=PJRT_NamedValue_STRUCT_SIZE;
        option.name="preallocate"; option.name_size=11;
        option.type=PJRT_NamedValue_kBool; option.bool_value=false; option.value_size=1;
        if (on_demand) { c.create_options=&option; c.num_options=1; }
        CALL(Client_Create,c);
        client.reset(c.client);
        ARGS(Client_PlatformName,p);
        p.client=c.client;
        CALL(Client_PlatformName,p);
        std::string platform(p.platform_name,p.platform_name_size);
        require(target && ((platform=="cpu" && !strcmp(target,"cpu")) ||
                           (platform=="cuda" && !strcmp(target,"cuda"))),"plugin target mismatch");
        ARGS(Client_AddressableDevices,d);
        d.client=c.client;
        CALL(Client_AddressableDevices,d);
        require(d.num_addressable_devices && (platform=="cpu" || d.num_addressable_devices==1),"need one available CPU device or exactly one GPU; set CUDA_VISIBLE_DEVICES");
        device=d.addressable_devices[0];
        ARGS(Device_GetDescription,g);
        g.device=device;
        CALL(Device_GetDescription,g);
        ARGS(DeviceDescription_Kind,k);
        k.device_description=g.device_description;
        CALL(DeviceDescription_Kind,k);
        kind=platform+"/"+std::string(k.device_kind,k.device_kind_size);
    }
};

// Linux x86_64 experimental envelope, never a TPR. Digest covers header and payload.
struct Header {
    char magic[8];
    uint32_t atoms, capacity, strain, payload;
    Hash plugin, device;
};
static_assert(sizeof(Header)==88);
constexpr size_t limit=256u<<20;
// fp32 GPU programs: GMXH2F32 is the fixed O-H-H graph, GMXMLF32 any atom count with padded edges.
bool single(const Header& h) { return !memcmp(h.magic,"GMXH2F32",8) || !memcmp(h.magic,"GMXMLF32",8); }
bool water(const Header& h) { return !memcmp(h.magic,"GMXH2F32",8) || !memcmp(h.magic,"GMXH2O01",8); }
void validate(const Header& h) {
    require(!memcmp(h.magic,"GMXPAIR1",8) || water(h) || single(h),"unknown model package");
    if(water(h)) require(h.atoms==3 && h.capacity==6 && h.strain==1,"invalid OHH specialization");
    require(h.atoms && h.atoms<=1000000 && h.capacity && h.capacity<=16000000 &&
            h.strain<=1 && h.payload && h.payload<=limit,"invalid package dimensions");
}
Header readHeader(const void* bytes,size_t size) {
    Header h{};
    require(bytes && size>=sizeof h+32,"truncated package");
    memcpy(&h,bytes,sizeof h);
    validate(h);
    return h;
}
// Header of a complete package whose digest matches.
Header openPackage(const void* bytes,size_t size) {
    const Header h=readHeader(bytes,size);
    require(size==sizeof h+h.payload+32,"package length mismatch");
    const auto hash=sha(bytes,size-32);
    require(!memcmp(hash.data(),static_cast<const char*>(bytes)+size-32,32),"package digest mismatch");
    return h;
}
void verifyOutput(PJRT_LoadedExecutable* loaded, const Header& h) {
    ARGS(LoadedExecutable_GetExecutable,g);
    g.loaded_executable=loaded;
    CALL(LoadedExecutable_GetExecutable,g);
    Executable owned(g.executable);
    ARGS(Executable_OutputElementTypes,t);
    t.executable=g.executable;
    CALL(Executable_OutputElementTypes,t);
    ARGS(Executable_OutputDimensions,d);
    d.executable=g.executable;
    CALL(Executable_OutputDimensions,d);
    require(t.num_output_types==1 && t.output_types[0]==(single(h)?PJRT_Buffer_Type_F32:PJRT_Buffer_Type_F64) &&
            d.num_outputs==1 && d.dim_sizes[0]==1 && d.dims[0]==1+3*h.atoms+9*h.strain,
            "wrong PJRT output layout");
}
} // namespace
