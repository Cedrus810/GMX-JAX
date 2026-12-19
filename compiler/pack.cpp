#include "pjrt_internal.hpp"

static std::string readFile(const char* path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    require(f.good() && f.tellg()>0 && size_t(f.tellg())<=limit,"bad compiler input");
    std::string data(size_t(f.tellg()),0);
    f.seekg(0);
    require(bool(f.read(data.data(),data.size())),"short read");
    return data;
}
int main(int argc,char** v) try {
    require(argc==3 || argc==9 || (argc==10 && !strcmp(v[9],"--mp-small-ohh")),"pack PLUGIN TARGET [MLIR OPTIONS N C STRAIN OUT]");
    Session s(v[1],v[2]);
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
    Header h{};
    memcpy(h.magic,argc==10 ? "GMXH2O01" : "GMXPAIR1",8);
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
