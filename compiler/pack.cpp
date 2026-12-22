#include "pjrt_internal.hpp"

static std::string readFile(const char* path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    require(f.good() && f.tellg()>0 && size_t(f.tellg())<=limit,"bad compiler input");
    std::string data(size_t(f.tellg()),0);
    f.seekg(0);
    require(bool(f.read(data.data(),data.size())),"short read");
    return data;
}
// Package kinds by command-line flag.
static const char* magicFor(const char* flag) {
    static constexpr const char* kinds[][2]={
        {"","GMXPAIR1"},                       // fp64 pair fixture
        {"--mp-small-ohh","GMXH2O01"},         // fp64 fixed O-H-H graph
        {"--mp-small-ohh-f32","GMXH2F32"},     // fp32 fixed O-H-H graph
        {"--f32","GMXMLF32"}};                 // fp32, any atom count, padded edges
    for (const auto& kind:kinds) if (!strcmp(flag,kind[0])) return kind[1];
    throw std::invalid_argument("unknown package kind");
}
int main(int argc,char** v) try {
    require(argc==3 || argc==9 || argc==10,
            "pack PLUGIN TARGET [MLIR OPTIONS N C STRAIN OUT [--mp-small-ohh|--mp-small-ohh-f32|--f32]]");
    Header h{};
    memcpy(h.magic,magicFor(argc==10 ? v[9] : ""),8);
    require(!single(h) || !strcmp(v[2],"cuda"),"fp32 programs target cuda");
    Session s(v[1],v[2],single(h));
    std::cout<<"device="<<s.kind<<" PJRT=0."<<api->pjrt_api_version.minor_version<<std::endl;
    if (argc==3) return 0;
    auto text=readFile(v[3]), opts=readFile(v[4]);
    PJRT_Program program{};
    program.struct_size=PJRT_Program_STRUCT_SIZE;
    program.format="mlir"; program.format_size=4;
    program.code=text.data(); program.code_size=text.size();
    ARGS(Client_Compile,c);
    c.client=s.client.get(); c.program=&program;
    c.compile_options=opts.data(); c.compile_options_size=opts.size();
    CALL(Client_Compile,c);
    LoadedExecutable loaded(c.executable);
    ARGS(LoadedExecutable_GetExecutable,g);
    g.loaded_executable=loaded.get();
    CALL(LoadedExecutable_GetExecutable,g);
    Executable executable(g.executable);
    ARGS(Executable_Serialize,b);
    b.executable=executable.get();
    CALL(Executable_Serialize,b);
    std::unique_ptr<PJRT_SerializedExecutable,decltype(b.serialized_executable_deleter)>
        bytes(b.serialized_executable,b.serialized_executable_deleter);
    require(b.serialized_bytes_size<=limit,"executable too large");
    h.atoms=std::stoul(v[5]); h.capacity=std::stoul(v[6]); h.strain=std::stoul(v[7]);
    h.plugin=s.plugin; h.device=sha(s.kind.data(),s.kind.size());
    h.payload=b.serialized_bytes_size;
    validate(h);
    verifyOutput(loaded.get(),h);
    std::string package(reinterpret_cast<const char*>(&h),sizeof h);
    package.append(b.serialized_bytes,h.payload);
    auto hash=sha(package.data(),package.size());
    std::ofstream out;
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.open(v[8],std::ios::binary);
    out.write(package.data(),package.size());
    out.write(reinterpret_cast<const char*>(hash.data()),hash.size());
    out.close();
    return 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
