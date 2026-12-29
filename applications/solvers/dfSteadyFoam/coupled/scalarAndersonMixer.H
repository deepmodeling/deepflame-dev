#ifndef scalarAndersonMixer_H
#define scalarAndersonMixer_H

#include "fvCFD.H"

namespace Foam
{
class CanteraMixture;

// Reduced-space Anderson acceleration for the segregated thermochemical
// fixed-point map.  The sparse scalar equations remain segregated; only a
// small dense least-squares problem (depth x depth) is solved from history.
class scalarAndersonMixer
{
    const fvMesh& mesh_;
    bool enabled_;
    bool speciesMetric_;
    scalar speciesMetricFloor_;
    scalarField speciesMetricWeights_;
    const CanteraMixture* candidateMixture_ = nullptr;
    scalar enthalpyScale_;
    bool preserveElements_;
    bool weightedElementProjection_;
    bool coupledFlow_;
    bool conservationMetric_;
    scalarField conservationResidual_, conservationWeights_;
    scalar velocityScale_;
    scalar pressureScale_;
    void packFlow(scalarField&, label) const;
    List<scalarField> elementBasis_;
    void projectSpecies(scalarField&) const;
    void projectSpeciesCorrection(scalarField&, const PtrList<volScalarField>&) const;
    scalar startIteration_;
    label depth_;
    scalar regularisation_;
    scalar maxCoefficientNorm_;
    scalar maxHistoryLengthRatio_;
    scalar minHistoryAngle_;
    scalar maxPredictedGain_;
    scalar maxStepRatio_;
    scalar restartResidualGrowth_;

    scalarField input_;
    scalarField previousResidual_;
    scalarField previousOutput_;
    List<scalarField> deltaResidualHistory_;
    List<scalarField> deltaOutputHistory_;
    bool inputStored_;
    bool previousStored_;
    scalar previousRawResidualNorm_;

    scalarField packState
    (
        const volScalarField&,
        const PtrList<volScalarField>&
    ) const;

    scalar weightedDot(const scalarField&, const scalarField&) const;

    bool solveFilteredQR
    (
        const scalarField&,
        DynamicList<label>&,
        scalarField&
    ) const;

    void appendHistory(const scalarField&, const scalarField&);

    void retainHistory(const DynamicList<label>&);

    void restartHistory();

public:

    scalarAndersonMixer
    (
        const fvMesh&,
        const dictionary&,
        const bool solveAbsolutePressure
    );

    bool enabled() const
    {
        return enabled_;
    }

    bool active() const
    {
        return enabled_ && mesh_.time().value() >= startIteration_;
    }

    bool coupledFlow() const { return coupledFlow_; }
    bool conservationMetric() const { return conservationMetric_; }
    void setConservationResidual(const scalarField& r) { conservationResidual_=r; }

    void initialiseElementProjection
    (
        const CanteraMixture&,
        const PtrList<volScalarField>&
    );

    void begin(const volScalarField&, const PtrList<volScalarField>&);

    bool mix
    (
        volScalarField&,
        PtrList<volScalarField>&,
        const volScalarField&
    );
};

}

#endif
