#include "gmx_bridge.hpp"
#include <fstream>
#include <iostream>
#include <memory>

using namespace gmxjax;
template<class F> void rejects(F f) {
    try { f(); }
    catch(const std::invalid_argument&) { return; }
    catch(const std::overflow_error&) { return; }
    throw std::runtime_error("missing rejection");
}

template<class T> void readExact(std::ifstream& in,T& item) {
    check(bool(in.read(reinterpret_cast<char*>(&item),sizeof item)),"short EFS vector");
}

// Independently reconstruct half pairs with the real host shift table.
// Do not use Torch's stored graph to build the local candidate list.
void testWater(gmx_nnpot_aot_handle_t* model,const char* vectors) {
    std::ifstream in(vectors,std::ios::binary);
    uint32_t header[4];
    readExact(in,header);
    check(header[0]==3 && header[1]==6 && header[2]==1 && header[3]>0,"wrong water vectors");
    std::array<int,3> perm{0,1,2};
    double maxE=0,maxF=0,maxS=0;
    for(unsigned frame=0;frame<header[3];++frame) {
        uint32_t edges;
        double x[9],reference[19];
        Box box;
        int32_t graph[30];
        readExact(in,edges);
        readExact(in,x); readExact(in,box); readExact(in,graph); readExact(in,reference);
        check(edges==6,"expected 6 active edges");
        std::array<gmx::RVec,3> local{}, force{};
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
            local[i][j]=real(x[3*perm[i]+j]);
            force[i][j]=real(10*i+j);
        }
        std::vector<Entry> half;
        for(int i=0;i<3;++i) for(int j=i+1;j<3;++j) {
            for(int s=0;s<gmx::c_numShiftVectors;++s) {
                auto im=gmx::shiftIndexToXYZ(s);
                double d2=0;
                for(int k=0;k<3;++k) {
                    double d=double(local[i][k])-local[j][k];
                    for(int u=0;u<3;++u) d+=im[u]*box[3*u+k];
                    d2+=d*d;
                }
                if(d2<.36) half.push_back({{i,j},s});
            }
        }
        check(half.size()==3,"incomplete half list");
        PairBridge adapter(3,6,box,.6);
        adapter.prepare(local,perm,half,true);
        auto view=adapter.frame();
        std::set<Edge> expected, actual;
        for(int i=0;i<6;++i) {
            expected.insert({graph[i],graph[i+6],graph[12+3*i],graph[13+3*i],graph[14+3*i]});
            actual.insert({view.src[i],view.dst[i],view.image[3*i],view.image[3*i+1],view.image[3*i+2]});
        }
        check(expected==actual && actual.size()==6,"MACE host graph mismatch");
        auto result=adapter.evaluate(model,force,true);
        maxE=std::max(maxE,std::abs(result.energy-reference[0]));
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
            maxF=std::max(maxF,std::abs(force[i][j]-(10*i+j)-reference[1+3*perm[i]+j]));
            maxS=std::max(maxS,std::abs(result.strain[3*i+j]-reference[10+3*i+j]));
        }
        std::next_permutation(perm.begin(),perm.end());
    }
    std::cout<<"MP-small real="<<sizeof(real)*8<<" frames="<<header[3]
             <<" max_abs E="<<maxE<<" F="<<maxF<<" strain="<<maxS<<std::endl;
    // Single-precision coordinates near 2 nm are rounded before subtracting a box length.
    if(sizeof(real)==4) check(maxE<.01 && maxF<.1 && maxS<.01,"FP32 host parity");
    else check(maxE<1e-4 && maxF<1e-3 && maxS<1e-4,"FP64 host parity");
    std::cout<<"PASS MP-small graph, permutation and additive forces\n";
}

int main(int argc,char** argv) try {
    check(argc==4 || argc==5,"bridge PLUGIN TARGET pair-efs.pkg");
    std::ifstream file(argv[3],std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(file)),{});
    gmx_nnpot_aot_handle_t* ptr=nullptr;
    gmx_nnpot_aot_load_args_t cfg{sizeof cfg,GMX_NNPOT_AOT_ABI_MAJOR,GMX_NNPOT_AOT_ABI_MINOR,
        argv[1],bytes.data(),bytes.size(),std::string(argv[2])=="cpu"?-1:0,1,&ptr};
    ++cfg.abi_major;
    check(gmx_nnpot_aot_load(&cfg)==GMX_NNPOT_AOT_ERR_ABI_MISMATCH && !ptr,"ABI rejection");
    --cfg.abi_major;
    if(gmx_nnpot_aot_load(&cfg)!=GMX_NNPOT_AOT_OK) throw std::runtime_error(gmx_nnpot_aot_last_error());
    std::unique_ptr<gmx_nnpot_aot_handle_t,decltype(&gmx_nnpot_aot_release)> handle(ptr,gmx_nnpot_aot_release);
    if(argc==5) {testWater(ptr,argv[4]); return 0;}
    gmx_nnpot_aot_binding_t* binding=nullptr;
    gmx_nnpot_aot_bind_args_t args{sizeof args,ptr,2,5,7,nullptr,&binding};
    check(gmx_nnpot_aot_bind(&args)==GMX_NNPOT_AOT_ERR_CAPACITY_EXCEEDED && !binding,
          "oversize binding accepted");
    args.edge_capacity=4;
    args.cuda_stream=&args;
    check(gmx_nnpot_aot_bind(&args)==GMX_NNPOT_AOT_ERR_UNSUPPORTED_TARGET && !binding,
          "unsupported stream accepted");
    args.cuda_stream=nullptr;
    check(gmx_nnpot_aot_bind(&args)==GMX_NNPOT_AOT_OK,"valid binding failed");
    gmx_nnpot_aot_enqueue_args_t invalid{};
    invalid.struct_size=sizeof invalid;
    invalid.binding=binding;
    check(gmx_nnpot_aot_enqueue(&invalid)==GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,
          "empty tensors accepted");
    gmx_nnpot_aot_release_binding(binding);
    const Box box{1.4,0,0,.32,1.3,0,-.16,.23,1.2};
    PairBridge bridge(2,4,box);
    for(int i=0;i<gmx::c_numShiftVectors;++i)
        check(gmx::ivecToShiftIndex(gmx::shiftIndexToXYZ(i))==i,"shift round trip");
    // Reverse local atom order. Reference coordinates are the pair.json first frame.
    std::array<gmx::RVec,2> x{gmx::RVec{real(.388),real(.1868),real(.432)},
                              gmx::RVec{real(.606),real(1.304),real(.36)}};
    std::array<int,2> map{1,0};
    std::vector<Entry> entries{{{0,1},gmx::xyzToShiftIndex(0,1,0)},
                               {{1,0},gmx::xyzToShiftIndex(0,-1,0)}};
    std::array<gmx::RVec,2> f{gmx::RVec{1,2,3},gmx::RVec{1,2,3}};
    bridge.prepare(x,map,entries,true);
    auto frame=bridge.frame();
    check(frame.edges==2 && frame.src[0]==0 && frame.dst[0]==1 &&
          frame.image[1]==-1 && frame.image[4]==1,"directed expansion");
    auto step=bridge.evaluate(ptr,f,true);
    check(std::abs(step.energy-24.15941836002448)<5e-5,"energy");
    check(std::abs(f[0][0]-134.2078878795)<.001 &&
          std::abs(f[1][1]+236.729430435)<.001,"force accumulation and scatter");
    check(std::abs(step.strain[1]+24.3504019)<.001,"shear");
    rejects([&]{bridge.evaluate(ptr,f,true);});
    rejects([&]{bridge.prepare(x,map,{},true);});
    rejects([&]{bridge.prepare(x,std::array<int,2>{0,0},entries,true);});
    rejects([&]{PairBridge small(2,1,box); small.prepare(x,map,entries,true);});
    entries.resize(1);
    auto wrong=entries;
    wrong[0].second=gmx::xyzToShiftIndex(0,-1,0);
    rejects([&]{bridge.prepare(x,map,wrong,true);});
    rejects([&]{bridge.frame();});
    for(int k=0;k<3;++k) x[0][k]+=real(box[3+k]);
    bridge.prepare(x,map,entries,false);
    check(bridge.frame().edges==2 && bridge.frame().image[1]==0,"wrapped image");
    auto next=bridge.evaluate(ptr,f,true);
    check(std::abs(next.energy-step.energy)<5e-5,"wrapped energy");
    x[0][0]+=real(.5);
    bridge.prepare(x,map,entries,false);
    check(bridge.frame().edges==0,"per-step pruning");
    auto before=f;
    check(bridge.evaluate(ptr,f,true).energy==0,"empty graph");
    for(int i=0;i<2;++i) for(int j=0;j<3;++j)
        check(f[i][j]==before[i][j],"empty force addition");
    std::cout<<"PASS GMX real="<<sizeof(real)*8<<" shifts="<<gmx::c_numShiftVectors
             <<" E="<<step.energy<<" shear="<<step.strain[1]<<"\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
