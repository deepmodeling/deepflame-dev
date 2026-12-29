#ifndef petscUPCoupledSolver_H
#define petscUPCoupledSolver_H

#include "fvCFD.H"
#include "globalIndex.H"

// Keep PETSc headers out of translation units that already include Cantera
// and OpenFOAM: PETSc 3.12's unqualified pow() conflicts with their overloads.
struct _p_Mat;
typedef _p_Mat* Mat;
struct _p_Vec;
typedef _p_Vec* Vec;
struct _p_KSP;
typedef _p_KSP* KSP;

namespace Foam
{

class petscUPCoupledSolver
{
    struct FaceFluxData
    {
        scalar phi;
        scalar phiConv;
        scalar phiMWI;
        vector dPhi_dUP;
        vector dPhi_dUN;
        scalar dPhi_dpDensityP;
        scalar dPhi_dpDensityN;
        scalar dPhi_dpMWIP;
        scalar dPhi_dpMWIN;

        scalar dPhi_dpP() const
        {
            return dPhi_dpDensityP + dPhi_dpMWIP;
        }
        scalar dPhi_dpN() const
        {
            return dPhi_dpDensityN + dPhi_dpMWIN;
        }
    };

    const fvMesh& mesh_;
    bool transonic_;
    bool solveAbsolutePressure_;
    const boolList prescribedMassFlow_;
    globalIndex globalCells_;
    labelList neighbourGlobalCell_;
    scalar damping_;
    scalar pressureStepFloorFraction_;
    scalar velocityStepThermoRatio_;
    scalar highOrderTermRelaxation_;
    bool reportHighOrderTermRelaxation_;
    bool verifyJacobian_;
    point jacobianPoint_;
    scalar jacobianVelocityEpsilon_;
    scalar jacobianPressureEpsilon_;
    bool verifyLinearPressureMWI_;
    vector linearPressureGradient_;
    mutable bool jacobianVerified_;
    mutable scalar previousMomentumResidual_;
    mutable scalar previousContinuityResidual_;
    mutable Mat coupledA_;
    mutable Vec coupledB_;
    mutable Vec coupledDx_;
    mutable KSP coupledKsp_;
    mutable Mat mwiGradient_;
    mutable Mat mwiProjection_;
    mutable Mat mwiProduct_;
    mutable Mat mwiMomentumProjection_;
    mutable Mat mwiMomentumProduct_;
    mutable bool coupledCacheInitialized_;
    mutable bool coupledPatternLocked_;
    mutable bool mwiGradientInitialized_;
    mutable bool mwiProductSymbolicInitialized_;
    mutable bool mwiMomentumProductSymbolicInitialized_;
    mutable autoPtr<surfaceVectorField> relaxedMomentumDeferredFlux_;

    petscUPCoupledSolver(const petscUPCoupledSolver&) = delete;
    void operator=(const petscUPCoupledSolver&) = delete;

    static void check(const int, const char*);

    void initializeCoupledCache() const;

    label globalCell(const label celli) const
    {
        return globalCells_.toGlobal(celli);
    }

    label dof(const label globalCelli, const direction cmpt) const
    {
        return 4*globalCelli + cmpt;
    }

    label ux(const label celli) const { return dof(globalCell(celli), 0); }
    label uy(const label celli) const { return dof(globalCell(celli), 1); }
    label uz(const label celli) const { return dof(globalCell(celli), 2); }
    label pr(const label celli) const { return dof(globalCell(celli), 3); }

    label neighbourGlobalCell(const label, const label) const;

    bool normalVelocityRespondsToCell
    (
        const label,
        const volVectorField&
    ) const;

    FaceFluxData evaluateCoupledFace
    (
        const point&, const point&,
        const vector&, const vector&,
        const scalar, const scalar,
        const scalar, const scalar,
        const scalar, const scalar,
        const vector&, const vector&,
        const scalar, const vector&,
        const scalar, const vector&,
        const scalar
    ) const;

    void addMomentum(Mat, fvVectorMatrix&) const;
    void addScalarMatrix(Mat, fvScalarMatrix&) const;
    void addPressureGradient(Mat, const volScalarField&) const;
    void addContinuityVelocity(Mat, const volScalarField&, const volVectorField&) const;
    void addMWIPressureGradientResponse
    (
        Mat,
        const volScalarField&,
        const volVectorField&,
        const surfaceScalarField&,
        const surfaceScalarField&,
        const surfaceVectorField&
    ) const;
    void verifyContinuityJacobian
    (
        Mat,
        const volVectorField&,
        const volScalarField&,
        const volScalarField&,
        const volScalarField&,
        const surfaceScalarField&,
        const surfaceScalarField&
    ) const;
    void verifyMomentumJacobian
    (
        Mat,
        fvVectorMatrix&,
        const volVectorField&,
        const volScalarField&,
        const volScalarField&,
        const volScalarField&,
        const surfaceScalarField&,
        const surfaceScalarField&,
        const surfaceScalarField&,
        const surfaceVectorField&,
        fvVectorMatrix&
    ) const;
    void verifyLinearPressureMWI
    (
        const surfaceScalarField&
    ) const;

public:
    petscUPCoupledSolver
    (
        const fvMesh&,
        const dictionary&,
        const bool solveAbsolutePressure,
        const volVectorField& U,
        const volScalarField& rho
    );
    ~petscUPCoupledSolver();

    void solve
    (
        fvVectorMatrix&,
        volVectorField&,
        volScalarField&,
        const volScalarField&,
        const volScalarField&,
        surfaceScalarField&,
        const volScalarField&,
        const label
    ) const;

    void acceptDensityAndReconstructFlux
    (
        volVectorField&,
        const volScalarField&,
        const volScalarField&,
        const volScalarField&,
        volScalarField&,
        const volScalarField&,
        surfaceScalarField&,
        const volScalarField&
    ) const;

};

} // End namespace Foam

#endif
