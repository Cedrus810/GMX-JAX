// Header-only, compiled separately against each pinned GROMACS tree.
// No host types cross the C ABI. Full-ML, single PP rank, fixed box only.
#pragma once
#include "gromacs/pbcutil/ishift.h"
#include "gmx_nnpot_aot.h"
#include <memory>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gmxjax {
using Entry = std::pair<std::pair<int,int>,int>;
using Box = std::array<double,9>;
using Image = std::array<int32_t,3>;
using Edge = std::array<int32_t,5>; // src, dst, image
struct Step {
    double energy{};
    std::array<double,9> strain{};
    std::vector<double> force;
};

inline void check(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
}

class PairBridge {
    uint32_t n_, capacity_;
    double cutoff_;
    std::vector<int> toModel_;
    std::vector<double> x_;
    Box box_;
    Box inverse_{};
    std::vector<int32_t> src_, dst_, image_;

    Image nearest(int a,int b) const {
        Image result{};
        for(int j=0;j<3;++j) {
            double value=0;
            for(int k=0;k<3;++k)
                value+=(x_[3*b+k]-x_[3*a+k])*inverse_[3*k+j];
            check(std::isfinite(value) && std::abs(value)<INT32_MAX-1,"image overflow");
            result[j]=int32_t(std::round(value));
        }
        return result;
    }
    bool active(int a,int b,Image im) const {
        double d2=0;
        for(int k=0;k<3;++k) {
            double d=x_[3*a+k]-x_[3*b+k];
            for(int j=0;j<3;++j) d+=im[j]*box_[3*j+k];
            d2+=d*d;
        }
        return d2<cutoff_*cutoff_;
    }
public:
    PairBridge(uint32_t n,uint32_t capacity,Box box,double cutoff=.4):n_(n),capacity_(capacity),cutoff_(cutoff),box_(box) {
        check(std::isfinite(cutoff) && cutoff>0,"invalid cutoff");
        check(n>0 && n<=1000000 && capacity>0 && capacity<=16000000,"bad shape");
        // Reciprocal columns from row cross products. The face-height test
        // guarantees any image inside the cutoff is recovered by rounding.
        for(int i=0;i<3;++i)
            for(int j=0;j<3;++j)
                inverse_[3*j+i]=box[3*((i+1)%3)+(j+1)%3]*box[3*((i+2)%3)+(j+2)%3]
                               -box[3*((i+1)%3)+(j+2)%3]*box[3*((i+2)%3)+(j+1)%3];
        double det=box[0]*inverse_[0]+box[1]*inverse_[3]+box[2]*inverse_[6];
        check(std::isfinite(det) && det>0,"bad box");
        for(auto& a:inverse_) a/=det;
        for(int j=0;j<3;++j)
            check(2*cutoff_*std::hypot(inverse_[j],inverse_[3+j],inverse_[6+j])<1,"small box");
    }

    // Input order is local. Rebuild entries carry the original GMX shift index.
    // Between rebuilds a wrapped atom can change image without changing its pair.
    void prepare(std::span<const gmx::RVec> local,std::span<const int> localToModel,
                 std::span<const Entry> excluded,bool rebuilt,bool audit=true) {
        toModel_.clear();
        check(local.size()==n_ && localToModel.size()==n_,"full ML rank required");
        x_.resize(3*n_);
        std::vector<bool> seen(n_);
        for(uint32_t l=0;l<n_;++l) {
            int m=localToModel[l];
            check(m>=0 && uint32_t(m)<n_ && !seen[m],"mapping must be a permutation");
            seen[m]=true;
            for(int j=0;j<3;++j) {
                check(std::isfinite(local[l][j]),"non-finite coordinate");
                x_[3*m+j]=local[l][j];
            }
        }
        std::set<Edge> edges;
        for(auto [pair,shift]:excluded) {
            auto [i,j]=pair;
            check(i>=0 && j>=0 && uint32_t(i)<n_ && uint32_t(j)<n_ && i!=j,"bad pair");
            check(shift>=0 && shift<gmx::c_numShiftVectors,"bad shift index");
            int a=localToModel[i], b=localToModel[j];
            auto v=gmx::shiftIndexToXYZ(shift);
            Image im=rebuilt ? Image{v[0],v[1],v[2]} : nearest(a,b);
            if (!active(a,b,im)) continue;
            edges.insert({a,b,im[0],im[1],im[2]});
            edges.insert({b,a,-im[0],-im[1],-im[2]});
        }
        if (edges.size()>capacity_)
            throw std::overflow_error("required directed edges="+std::to_string(edges.size()));
        if (audit) {
            // Deliberately O(N^2) for reference validation only.
            for(uint32_t a=0;a<n_;++a) for(uint32_t b=a+1;b<n_;++b) {
                auto im=nearest(a,b);
                if(active(a,b,im))
                    check(edges.contains({int(a),int(b),im[0],im[1],im[2]}),
                          "missing in-cutoff pair or wrong rebuild shift");
            }
        }
        src_.clear(); dst_.clear(); image_.clear();
        for(auto e:edges) {
            src_.push_back(e[0]); dst_.push_back(e[1]);
            image_.insert(image_.end(),e.begin()+2,e.end());
        }
        toModel_.assign(localToModel.begin(),localToModel.end());
    }

    struct Graph {
        uint32_t edges;
        const int32_t *src, *dst, *image;
    };
    Graph frame() const {
        check(toModel_.size()==n_,"prepare a frame first");
        return {uint32_t(src_.size()),src_.data(),dst_.data(),image_.data()};
    }
    Step evaluate(gmx_nnpot_aot_handle_t* handle,std::span<gmx::RVec> localForce,bool strain) {
        check(localForce.size()==n_,"force length mismatch");
        auto f=frame();
        std::vector<int> mapping;
        mapping.swap(toModel_); // consume even if the runtime rejects the step
        Step result;
        result.force.resize(3*n_);
        gmx_nnpot_aot_binding_t* raw=nullptr;
        gmx_nnpot_aot_bind_args_t args{sizeof args,handle,n_,capacity_,strain?7u:3u,nullptr,&raw};
        if(gmx_nnpot_aot_bind(&args)!=GMX_NNPOT_AOT_OK)
            throw std::runtime_error(gmx_nnpot_aot_last_error());
        std::unique_ptr<gmx_nnpot_aot_binding_t,decltype(&gmx_nnpot_aot_release_binding)>
                binding(raw,gmx_nnpot_aot_release_binding);
        std::vector<uint8_t> mask(capacity_);
        std::fill_n(mask.begin(),f.edges,1);
        src_.resize(capacity_); dst_.resize(capacity_); image_.resize(3*capacity_);
        auto tensor=[](void* data,gmx_nnpot_aot_dtype_t type,int64_t rows,int64_t cols=0,bool out=false) {
            gmx_nnpot_aot_tensor_desc_t t{};
            t.struct_size=sizeof t; t.data=data; t.dtype=type;
            t.ownership=out?GMX_NNPOT_AOT_OWNERSHIP_BORROWED_MUTABLE:GMX_NNPOT_AOT_OWNERSHIP_BORROWED_READONLY;
            t.rank=cols?2:1; t.dims[0]=rows; t.dims[1]=cols;
            return t;
        };
        constexpr auto fp=GMX_NNPOT_AOT_DTYPE_F64;
        constexpr auto idx=GMX_NNPOT_AOT_DTYPE_I32;
        gmx_nnpot_aot_enqueue_args_t call{};
        call.struct_size=sizeof call; call.binding=raw;
        call.positions=tensor(x_.data(),fp,n_,3);
        call.box=tensor(box_.data(),fp,3,3);
        call.src_indices=tensor(src_.data(),idx,capacity_);
        call.dst_indices=tensor(dst_.data(),idx,capacity_);
        call.edge_shifts=tensor(image_.data(),idx,capacity_,3);
        call.edge_mask=tensor(mask.data(),GMX_NNPOT_AOT_DTYPE_U8,capacity_);
        call.out_energy=tensor(&result.energy,fp,1,0,true);
        call.out_forces=tensor(result.force.data(),fp,n_,3,true);
        if(strain) call.out_strain_deriv=tensor(result.strain.data(),fp,3,3,true);
        if(gmx_nnpot_aot_enqueue(&call)!=GMX_NNPOT_AOT_OK)
            throw std::runtime_error(gmx_nnpot_aot_last_error());
        std::vector<gmx::RVec> next(localForce.begin(),localForce.end());
        for(uint32_t i=0;i<n_;++i) for(int j=0;j<3;++j) {
            double sum=double(next[i][j])+result.force[3*mapping[i]+j];
            check(std::isfinite(sum) && std::abs(sum)<=std::numeric_limits<real>::max(),
                  "force overflow");
            next[i][j]=real(sum);
        }
        std::copy(next.begin(),next.end(),localForce.begin());
        return result;
    }
};
} // namespace gmxjax
