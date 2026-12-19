// Standalone compile target. Registration is intentionally outside this experiment.
#include "gmxpre.h"
#include "gromacs/mdrunutility/mdmodulesnotifiers.h"
#include "gromacs/mdtypes/enerdata.h"
#include "gromacs/mdtypes/forceoutput.h"
#include "gromacs/mdtypes/iforceprovider.h"
#include "gromacs/utility/mpicomm.h"
#include "../common/gmx_bridge.hpp"
#include <memory>
#include <numeric>
#include <type_traits>

namespace gmxjax {
static_assert(std::is_same_v<Entry,gmx::MDModulesPairlistConstructedSignal::PairlistEntry>);
class ReferenceProvider final : public gmx::IForceProvider {
    std::unique_ptr<gmx_nnpot_aot_handle_t,decltype(&gmx_nnpot_aot_release)> model_{nullptr,gmx_nnpot_aot_release};
    std::vector<int> mapping_;
    std::vector<Entry> candidates_;
    Box box_;
    PairBridge bridge_;
    bool notified_=false;
public:
    ReferenceProvider(gmx_nnpot_aot_load_args_t config, uint32_t n, uint32_t capacity, Box box, double cutoffNm)
        :mapping_(n),box_(box),bridge_(n,capacity,box,cutoffNm) {
        gmx_nnpot_aot_handle_t* raw=nullptr;
        config.out_handle=&raw;
        if(gmx_nnpot_aot_load(&config)!=GMX_NNPOT_AOT_OK) throw std::runtime_error(gmx_nnpot_aot_last_error());
        model_.reset(raw);
        std::iota(mapping_.begin(),mapping_.end(),0);
    }
    void reorder(std::span<const int> localToModel) {
        notified_=false;
        check(localToModel.size()==mapping_.size(),"invalid mapping length");
        mapping_.assign(localToModel.begin(),localToModel.end());
    }
    void pairs(const gmx::MDModulesPairlistConstructedSignal& signal) {
        notified_=false;
        candidates_.clear();
        for(auto entry:signal.excludedPairlist_) candidates_.push_back(entry);
        notified_=true;
    }
    void calculateForces(const gmx::ForceProviderInput&,gmx::ForceProviderOutput*) override;
};

void ReferenceProvider::calculateForces(const gmx::ForceProviderInput& in,
                                         gmx::ForceProviderOutput* out) {
    check(out && !in.mpiComm_.isParallel() && !in.dd_,"single PP rank without DD required");
    check(notified_,"expected new excluded pair list on every step (nstlist=1)");
    notified_=false;
    auto n=mapping_.size();
    auto force=out->forceWithVirial_.force();
    check(in.homenr_>=0 && size_t(in.homenr_)==n && in.x_.size()>=n && force.size()>=n,
          "full ML host input required");
    for(int i=0;i<3;++i) for(int j=0;j<3;++j)
        check(double(in.box_[i][j])==box_[3*i+j],"variable box not supported");
    bridge_.prepare({in.x_.data(),n},mapping_,candidates_,true);
    auto result=bridge_.evaluate(model_.get(),{force.data(),n},true);
    out->enerd_.term[InteractionFunction::NeuralNetworkPotentialEnergy]=real(result.energy);
    // Right strain of row vectors. Verified against the upstream 2027 virial fixture.
    matrix v{};
    for(int i=0;i<3;++i) for(int j=0;j<3;++j)
        v[i][j]=real(.5*result.strain[3*i+j]);
    out->forceWithVirial_.addVirialContribution(v);
}
} // namespace gmxjax
