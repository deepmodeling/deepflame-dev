#include <petscksp.h>
#include "petscUPCoupledSolver.H"
#include "Pstream.H"
#include "processorFvPatch.H"
#include "syncTools.H"
#include "upwind.H"
#include "massFlowInlets.H"
#include <type_traits>
#include <vector>

namespace Foam
{

namespace
{

bool isLegacyBoundedGaussUpwind
(
    const fvMesh& mesh,
    const word& name
)
{
    ITstream& schemeData = mesh.divScheme(name);
    const bool matches =
        schemeData.size() == 3
     && schemeData[0].isWord()
     && schemeData[0].wordToken() == "bounded"
     && schemeData[1].isWord()
     && schemeData[1].wordToken() == "Gauss"
     && schemeData[2].isWord()
     && schemeData[2].wordToken() == "upwind";
    schemeData.rewind();
    return matches;
}


bool divSchemeStartsWith
(
    const fvMesh& mesh,
    const word& name,
    const word& firstWord
)
{
    ITstream& schemeData = mesh.divScheme(name);
    const bool matches =
        schemeData.size()
     && schemeData[0].isWord()
     && schemeData[0].wordToken() == firstWord;
    schemeData.rewind();
    return matches;
}


// OpenFOAM's corrected snGrad decomposition is
//
//   snGrad(p) = delta*(pN - pP) + corrVec & interpolate(grad(p))
//
// and the momentum-interpolation counter term is
// interpolate(grad(p)) & nf.  The pressure defect used by MWI is therefore
// delta*(pN-pP) - interpolate(grad(p)) & (nf-corrVec).
vector mwiGradientDirection
(
    const vector& Sf,
    const vector& nonOrthCorrectionVector
)
{
    return Sf/(mag(Sf) + VSMALL) - nonOrthCorrectionVector;
}


scalar mwiPressureDefect
(
    const scalar pP,
    const scalar pN,
    const vector& gradPP,
    const vector& gradPN,
    const scalar weightP,
    const scalar nonOrthDeltaCoeff,
    const vector& gradientDirection
)
{
    const vector interpolatedGradP =
        weightP*gradPP + (1.0 - weightP)*gradPN;

    return
        nonOrthDeltaCoeff*(pN - pP)
      - (interpolatedGradP & gradientDirection);
}


// OpenFOAM-7 rhoSimpleFoam splits the transonic pressure flux into
//
//   phiH -= interpolate(psi*p)*phiH/interpolate(rho)
//   div(phiH) + div(phid*p),
//   phid = interpolate(psi)*phiH/interpolate(rho).
//
// For this coupled [U,p] solver, retain that same split and use the
// OpenFOAM upwind weight pos0(phid).  rhoCoefficient is the coefficient of
// the volume flux after the split; the pressure coefficients are exactly
// those of fvm::div(phid,p) with upwind interpolation.  The upwind selector
// is frozen during one coupled correction, as it is in OpenFOAM's matrix.
struct ConvectiveFaceData
{
    scalar flux;
    scalar rhoCoefficient;
    scalar dFluxDpP;
    scalar dFluxDpN;
};


ConvectiveFaceData convectiveFaceData
(
    const bool transonic,
    const vector& UP,
    const vector& UN,
    const scalar pP,
    const scalar pN,
    const scalar rhoF,
    const scalar psiP,
    const scalar psiN,
    const scalar weightP,
    const vector& Sf
)
{
    const scalar weightN = 1.0 - weightP;
    const scalar volumeFlux = (weightP*UP + weightN*UN) & Sf;

    ConvectiveFaceData C;
    if (!transonic)
    {
        C.rhoCoefficient = rhoF;
        C.flux = rhoF*volumeFlux;
        C.dFluxDpP = weightP*psiP*volumeFlux;
        C.dFluxDpN = weightN*psiN*volumeFlux;
        return C;
    }

    const scalar psiF = weightP*psiP + weightN*psiN;
    const scalar psiPFace = weightP*psiP*pP + weightN*psiN*pN;
    const scalar phid = psiF*volumeFlux;
    const scalar upwindWeightP = pos0(phid);
    const scalar pUpwind = upwindWeightP*pP + (1.0-upwindWeightP)*pN;

    C.rhoCoefficient = rhoF - psiPFace + psiF*pUpwind;
    C.flux = C.rhoCoefficient*volumeFlux;
    C.dFluxDpP = phid*upwindWeightP;
    C.dFluxDpN = phid*(1.0-upwindWeightP);
    return C;
}

}

void petscUPCoupledSolver::check(const int ierr, const char* where)
{
    if (ierr)
    {
        FatalErrorInFunction
            << "PETSc call failed in " << where << " with error " << ierr
            << exit(FatalError);
    }
}


petscUPCoupledSolver::petscUPCoupledSolver
(
    const fvMesh& mesh,
    const dictionary& controls,
    const bool solveAbsolutePressure,
    const volVectorField& U,
    const volScalarField& rho
)
:
    mesh_(mesh),
    transonic_(controls.lookupOrDefault<bool>("transonic", false)),
    solveAbsolutePressure_(solveAbsolutePressure),
    prescribedMassFlow_(massFlowInlets(U, rho)),
    globalCells_(mesh.nCells()),
    neighbourGlobalCell_
    (
        mesh.nFaces() - mesh.nInternalFaces(),
        -1
    ),
    damping_(controls.lookupOrDefault<scalar>("coupledDamping", 0.5)),
    pressureStepFloorFraction_
    (
        controls.lookupOrDefault<scalar>
        ("pressureStepFloorFraction", 0.1)
    ),
    velocityStepThermoRatio_
    (
        controls.lookupOrDefault<scalar>
        ("velocityStepThermoRatio", 1.0)
    ),
    highOrderTermRelaxation_
    (
        controls.lookupOrDefault<scalar>("highOrderTermRelaxation", 1.0)
    ),
    reportHighOrderTermRelaxation_
    (
        controls.lookupOrDefault<bool>
        (
            "reportHighOrderTermRelaxation",
            false
        )
    ),
    verifyJacobian_(controls.lookupOrDefault<bool>("verifyJacobian", false)),
    jacobianPoint_
    (
        controls.lookupOrDefault<point>
        (
            "jacobianPoint",
            point(5e-5, 1e-3, 0)
        )
    ),
    jacobianVelocityEpsilon_
    (
        controls.lookupOrDefault<scalar>("jacobianVelocityEpsilon", 1e-6)
    ),
    jacobianPressureEpsilon_
    (
        controls.lookupOrDefault<scalar>("jacobianPressureEpsilon", 1.0)
    ),
    verifyLinearPressureMWI_
    (
        controls.lookupOrDefault<bool>("verifyLinearPressureMWI", false)
    ),
    linearPressureGradient_
    (
        controls.lookupOrDefault<vector>
        (
            "linearPressureGradient",
            vector(1e6, 2e6, -1e6)
        )
    ),
    jacobianVerified_(false),
    previousMomentumResidual_(-1),
    previousContinuityResidual_(-1),
    coupledA_(nullptr),
    coupledB_(nullptr),
    coupledDx_(nullptr),
    coupledKsp_(nullptr),
    mwiGradient_(nullptr),
    mwiProjection_(nullptr),
    mwiProduct_(nullptr),
    mwiMomentumProjection_(nullptr),
    mwiMomentumProduct_(nullptr),
    coupledCacheInitialized_(false),
    coupledPatternLocked_(false),
    mwiGradientInitialized_(false),
    mwiProductSymbolicInitialized_(false),
    mwiMomentumProductSymbolicInitialized_(false),
    relaxedMomentumDeferredFlux_(nullptr)
{
    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch = mesh_.boundary()[patchi];
        if (patch.coupled() && !isA<processorFvPatch>(patch))
        {
            FatalErrorInFunction
                << "Coupled patch " << patch.name() << " of type "
                << patch.type() << " is not supported yet. Only processor "
                << "interfaces are implemented for parallel assembly."
                << exit(FatalError);
        }

        if (isA<processorFvPatch>(patch))
        {
            forAll(patch, facei)
            {
                const label bFacei =
                    patch.start() - mesh_.nInternalFaces() + facei;
                neighbourGlobalCell_[bFacei] =
                    globalCell(patch.faceCells()[facei]);
            }
        }
    }

    if (Pstream::parRun())
    {
        syncTools::swapBoundaryFaceList(mesh_, neighbourGlobalCell_);
    }

    if (damping_ <= 0 || damping_ > 1)
    {
        FatalIOErrorInFunction(controls)
            << "coupledDamping must satisfy 0 < coupledDamping <= 1"
            << exit(FatalIOError);
    }

    if
    (
        pressureStepFloorFraction_ <= 0
     || pressureStepFloorFraction_ >= 1
    )
    {
        FatalIOErrorInFunction(controls)
            << "pressureStepFloorFraction must satisfy "
            << "0 < pressureStepFloorFraction < 1"
            << exit(FatalIOError);
    }

    if (velocityStepThermoRatio_ <= 0)
    {
        FatalIOErrorInFunction(controls)
            << "velocityStepThermoRatio must be greater than zero"
            << exit(FatalIOError);
    }

    if
    (
        highOrderTermRelaxation_ <= 0
     || highOrderTermRelaxation_ > 1
    )
    {
        FatalIOErrorInFunction(controls)
            << "highOrderTermRelaxation must satisfy "
            << "0 < highOrderTermRelaxation <= 1"
            << exit(FatalIOError);
    }

    const bool legacyMomentumUpwind =
        isLegacyBoundedGaussUpwind(mesh_, "div(phi,U)");
    const bool deferredMomentumConvection =
        divSchemeStartsWith(mesh_, "div(phi,U)", "bounded")
     && !legacyMomentumUpwind;

    if
    (
        deferredMomentumConvection
     && highOrderTermRelaxation_ < 1.0
    )
    {
        const surfaceScalarField& phi =
            mesh_.lookupObject<surfaceScalarField>("phi");
        const volVectorField& U =
            mesh_.lookupObject<volVectorField>("U");

        relaxedMomentumDeferredFlux_.reset
        (
            new surfaceVectorField
            (
                IOobject
                (
                    "relaxedMomentumDeferredFlux",
                    mesh_.time().timeName(),
                    mesh_,
                    IOobject::READ_IF_PRESENT,
                    IOobject::AUTO_WRITE
                ),
                0.0*phi*fvc::interpolate(U)
            )
        );
    }

    Info<< "PETSc momentum flux Jacobian: "
        << (legacyMomentumUpwind
          ? "legacy upwind face response"
          : deferredMomentumConvection
          ? "bounded-upwind response with configured deferred correction"
          : "configured frozen face interpolation") << nl
        << "Momentum high-order-term relaxation: "
        << (deferredMomentumConvection ? highOrderTermRelaxation_ : 1.0)
        << (deferredMomentumConvection ? "" : " (inactive)") << nl
        << "Compressible pressure formulation: "
        << (transonic_ ? "OpenFOAM transonic phid/upwind" : "subsonic")
        << nl
        << "Pressure anchoring: "
        << (solveAbsolutePressure_
          ? "absolute compressible pressure (all continuity rows retained)"
          : "OpenFOAM reference-cell behaviour when required")
        << nl
        << "Detected prescribed mass-flow patches:";
    forAll(prescribedMassFlow_, patchi)
    {
        if (prescribedMassFlow_[patchi]) Info<< ' ' << mesh_.boundary()[patchi].name();
    }
    Info<< endl;

    static_assert
    (
        std::is_same<PetscScalar, scalar>::value,
        "PETSc scalar precision must match OpenFOAM scalar precision"
    );

    PetscBool initialised = PETSC_FALSE;
    check(PetscInitialized(&initialised), "PetscInitialized");
    if (!initialised)
    {
        check(PetscInitializeNoArguments(), "PetscInitializeNoArguments");
    }
}


petscUPCoupledSolver::~petscUPCoupledSolver()
{
    if (coupledKsp_)
    {
        check(KSPDestroy(&coupledKsp_), "KSPDestroy cached coupled KSP");
    }
    if (coupledDx_)
    {
        check(VecDestroy(&coupledDx_), "VecDestroy cached coupled increment");
    }
    if (coupledB_)
    {
        check(VecDestroy(&coupledB_), "VecDestroy cached coupled RHS");
    }
    if (coupledA_)
    {
        check(MatDestroy(&coupledA_), "MatDestroy cached coupled matrix");
    }
    if (mwiProduct_)
    {
        check(MatDestroy(&mwiProduct_), "MatDestroy cached MWI product");
    }
    if (mwiMomentumProduct_)
    {
        check
        (
            MatDestroy(&mwiMomentumProduct_),
            "MatDestroy cached MWI momentum product"
        );
    }
    if (mwiMomentumProjection_)
    {
        check
        (
            MatDestroy(&mwiMomentumProjection_),
            "MatDestroy cached MWI momentum projection"
        );
    }
    if (mwiProjection_)
    {
        check(MatDestroy(&mwiProjection_), "MatDestroy cached MWI projection");
    }
    if (mwiGradient_)
    {
        check(MatDestroy(&mwiGradient_), "MatDestroy cached MWI gradient");
    }
}


void petscUPCoupledSolver::initializeCoupledCache() const
{
    if (coupledCacheInitialized_)
    {
        return;
    }

    const PetscInt localSize = 4*mesh_.nCells();
    const PetscInt globalSize = 4*globalCells_.size();
    check
    (
        MatCreateAIJ
        (
            PETSC_COMM_WORLD,
            localSize,
            localSize,
            globalSize,
            globalSize,
            32,
            nullptr,
            16,
            nullptr,
            &coupledA_
        ),
        "MatCreateAIJ cached coupled matrix"
    );
    check(MatSetBlockSize(coupledA_, 4), "MatSetBlockSize cached coupled matrix");
    check
    (
        MatCreateVecs(coupledA_, &coupledDx_, &coupledB_),
        "MatCreateVecs cached coupled vectors"
    );

    PetscInt rowStart = -1;
    PetscInt rowEnd = -1;
    check
    (
        MatGetOwnershipRange(coupledA_, &rowStart, &rowEnd),
        "MatGetOwnershipRange cached coupled matrix"
    );
    const PetscInt expectedStart =
        4*globalCells_.offset(Pstream::myProcNo());
    const PetscInt expectedEnd = expectedStart + localSize;
    if (rowStart != expectedStart || rowEnd != expectedEnd)
    {
        FatalErrorInFunction
            << "PETSc/OpenFOAM ownership mismatch on processor "
            << Pstream::myProcNo() << ": PETSc [" << rowStart << ','
            << rowEnd << ") expected [" << expectedStart << ','
            << expectedEnd << ')' << exit(FatalError);
    }

    check(KSPCreate(PETSC_COMM_WORLD, &coupledKsp_), "KSPCreate cached coupled KSP");
    check(KSPSetType(coupledKsp_, KSPPREONLY), "KSPSetType MUMPS direct");
    PC pc;
    check(KSPGetPC(coupledKsp_, &pc), "KSPGetPC cached coupled KSP");
    check(PCSetType(pc, PCLU), "PCSetType cached LU");
    check
    (
        PCFactorSetMatSolverType(pc, MATSOLVERMUMPS),
        "PCFactorSetMatSolverType cached MUMPS"
    );
    check
    (
        PCFactorSetReuseOrdering(pc, PETSC_TRUE),
        "PCFactorSetReuseOrdering cached MUMPS"
    );
    check
    (
        PCFactorSetReuseFill(pc, PETSC_TRUE),
        "PCFactorSetReuseFill cached MUMPS"
    );

    coupledCacheInitialized_ = true;
}


void petscUPCoupledSolver::verifyMomentumJacobian
(
    Mat A,
    fvVectorMatrix& UEqn,
    const volVectorField& U,
    const volScalarField& p,
    const volScalarField& rho,
    const volScalarField& psi,
    const surfaceScalarField& rhoF,
    const surfaceScalarField& rhorAUf,
    const surfaceScalarField& kernelPhi,
    const surfaceVectorField& UTransportFace,
    fvVectorMatrix& convectionCorrection
) const
{
    const bool legacyMomentumUpwind =
        isLegacyBoundedGaussUpwind(mesh_, "div(phi,U)");
    const surfaceScalarField& nonOrthDeltaCoeffs =
        mesh_.nonOrthDeltaCoeffs();
    const surfaceVectorField mwiGradientDirections
    (
        IOobject
        (
            "mwiGradientDirections",
            p.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        mesh_.Sf()/mesh_.magSf() - mesh_.nonOrthCorrectionVectors()
    );
    scalar localMin = GREAT;
    label localCell = -1;
    forAll(mesh_.C(), celli)
    {
        const scalar d2 = magSqr(mesh_.C()[celli] - jacobianPoint_);
        if (d2 < localMin) { localMin = d2; localCell = celli; }
    }
    scalar globalMin = localMin;
    reduce(globalMin, minOp<scalar>());
    label targetGlobal = -1;
    if (localCell >= 0 && mag(localMin - globalMin) < SMALL)
        targetGlobal = globalCell(localCell);
    reduce(targetGlobal, maxOp<label>());
    const label targetProc = globalCells_.whichProcID(targetGlobal);
    auto verificationNormalVelocityResponds = [&](const label patchi)
    {
        return
            U.boundaryField()[patchi].type()
         == "pressureInletOutletVelocity"
         || normalVelocityRespondsToCell(patchi, U);
    };

    auto response =
    [&]
    (
        const label perturbedGlobal,
        const direction unknownCmpt,
        const direction equationCmpt,
        const scalar eps
    ) -> scalar
    {
        volVectorField dU
        (
            IOobject("momentumJacobianDeltaU", p.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE), U
        );
        volScalarField dP
        (
            IOobject("momentumJacobianDeltaP", p.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE), p
        );
        dU.primitiveFieldRef() = vector::zero;
        dP.primitiveFieldRef() = scalar(0);
        forAll(mesh_.boundary(), patchi)
        {
            if (U.boundaryField()[patchi].fixesValue())
                dU.boundaryFieldRef()[patchi] == vector::zero;
            if (p.boundaryField()[patchi].fixesValue())
                dP.boundaryFieldRef()[patchi] == scalar(0);
        }
        if (globalCells_.isLocal(perturbedGlobal))
        {
            const label c = globalCells_.toLocal(perturbedGlobal);
            if (unknownCmpt < 3) dU[c].component(unknownCmpt) = eps;
            else dP[c] = eps;
        }
        dU.correctBoundaryConditions();
        dP.correctBoundaryConditions();

        surfaceScalarField dPhi
        (
            IOobject
            (
                "momentumJacobianDeltaPhi",
                p.time().timeName(),
                mesh_,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            mesh_,
            dimensionedScalar
            (
                "zero",
                rhoF.dimensions()*dimVelocity*dimArea,
                0
            )
        );

        const labelUList& own = mesh_.owner();
        const labelUList& nei = mesh_.neighbour();
        const scalarField& weights = mesh_.weights().primitiveField();
        forAll(nei, facei)
        {
            const label P = own[facei];
            const label N = nei[facei];
            const scalar wP = weights[facei];
            const scalar wN = 1.0 - wP;
            const vector& SfF = mesh_.Sf()[facei];
            const ConvectiveFaceData C = convectiveFaceData
            (
                transonic_, U[P], U[N], p[P], p[N], rhoF[facei],
                psi[P], psi[N], wP, SfF
            );
            dPhi[facei] =
                C.rhoCoefficient*((wP*dU[P] + wN*dU[N]) & SfF)
              + C.dFluxDpP*dP[P] + C.dFluxDpN*dP[N]
              - rhorAUf[facei]*mesh_.magSf()[facei]
               *nonOrthDeltaCoeffs[facei]*(dP[N] - dP[P]);
        }

        vectorField remoteDU
        (
            mesh_.nFaces() - mesh_.nInternalFaces(),
            vector::zero
        );
        forAll(mesh_.boundary(), patchi)
        {
            const fvPatch& patch = mesh_.boundary()[patchi];
            if (isA<processorFvPatch>(patch))
                forAll(patch, fi)
                    remoteDU[patch.start()-mesh_.nInternalFaces()+fi] =
                        dU[patch.faceCells()[fi]];
        }
        if (Pstream::parRun()) syncTools::swapBoundaryFaceList(mesh_, remoteDU);

        scalarField remoteDP(remoteDU.size(), 0);
        forAll(mesh_.boundary(), patchi)
        {
            const fvPatch& patch = mesh_.boundary()[patchi];
            if (isA<processorFvPatch>(patch))
            {
                forAll(patch, facei)
                {
                    const label bFacei =
                        patch.start() - mesh_.nInternalFaces() + facei;
                    remoteDP[bFacei] = dP[patch.faceCells()[facei]];
                }
            }
        }
        if (Pstream::parRun())
        {
            syncTools::swapBoundaryFaceList(mesh_, remoteDP);
        }

        forAll(mesh_.boundary(), patchi)
        {
            const fvPatch& patch = mesh_.boundary()[patchi];
            if (isA<processorFvPatch>(patch))
            {
                const scalarField& wb =
                    mesh_.weights().boundaryField()[patchi];
                const tmp<vectorField> tUN =
                    U.boundaryField()[patchi].patchNeighbourField();
                const tmp<scalarField> tPN =
                    p.boundaryField()[patchi].patchNeighbourField();
                const tmp<scalarField> tPsiN =
                    psi.boundaryField()[patchi].patchNeighbourField();
                forAll(patch, facei)
                {
                    const label bFacei =
                        patch.start() - mesh_.nInternalFaces() + facei;
                    const label P = patch.faceCells()[facei];
                    const scalar wP = wb[facei];
                    const scalar wN = 1.0 - wP;
                    const vector& SfB =
                        mesh_.Sf().boundaryField()[patchi][facei];
                    const ConvectiveFaceData C = convectiveFaceData
                    (
                        transonic_, U[P], tUN()[facei], p[P], tPN()[facei],
                        rhoF.boundaryField()[patchi][facei], psi[P],
                        tPsiN()[facei], wP, SfB
                    );

                    dPhi.boundaryFieldRef()[patchi][facei] =
                        C.rhoCoefficient
                       *((wP*dU[P] + wN*remoteDU[bFacei]) & SfB)
                      + C.dFluxDpP*dP[P]
                      + C.dFluxDpN*remoteDP[bFacei]
                      - rhorAUf.boundaryField()[patchi][facei]
                       *mesh_.magSf().boundaryField()[patchi][facei]
                       *nonOrthDeltaCoeffs.boundaryField()[patchi][facei]
                       *(remoteDP[bFacei] - dP[P]);
                }
            }
            else
            {
                forAll(patch, facei)
                {
                    const label P = patch.faceCells()[facei];
                    const vector& SfB =
                        mesh_.Sf().boundaryField()[patchi][facei];
                    scalar value = verificationNormalVelocityResponds(patchi)
                        ? rho.boundaryField()[patchi][facei]
                         *(dU[P] & SfB)
                        : 0;
                    if
                    (
                        !p.boundaryField()[patchi].fixesValue()
                     && !prescribedMassFlow_[patchi]
                    )
                    {
                        value +=
                            psi.boundaryField()[patchi][facei]*dP[P]
                           *(U.boundaryField()[patchi][facei] & SfB);
                    }
                    else if (verificationNormalVelocityResponds(patchi))
                    {
                        value +=
                            rhorAUf.boundaryField()[patchi][facei]
                           *mesh_.magSf().boundaryField()[patchi][facei]
                           *nonOrthDeltaCoeffs.boundaryField()[patchi][facei]
                           *dP[P];
                    }
                    dPhi.boundaryFieldRef()[patchi][facei] = value;
                }
            }
        }

        const tmp<volVectorField> tGradDP = fvc::grad(dP);
        surfaceScalarField dRhieChowCounter
        (
            IOobject
            (
                "momentumJacobianRhieChowCounter",
                p.time().timeName(),
                mesh_,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            rhorAUf*mesh_.magSf()
           *(fvc::interpolate(tGradDP()) & mwiGradientDirections)
        );
        forAll(mesh_.boundary(), patchi)
        {
            const fvPatch& patch = mesh_.boundary()[patchi];
            if (!isA<processorFvPatch>(patch))
            {
                if
                (
                    !p.boundaryField()[patchi].fixesValue()
                 || !verificationNormalVelocityResponds(patchi)
                )
                {
                    dRhieChowCounter.boundaryFieldRef()[patchi] = scalar(0);
                }
                else
                {
                    forAll(patch, facei)
                    {
                        const label P = patch.faceCells()[facei];
                        dRhieChowCounter.boundaryFieldRef()[patchi][facei] =
                            rhorAUf.boundaryField()[patchi][facei]
                           *mesh_.magSf().boundaryField()[patchi][facei]
                           *
                            (
                                tGradDP()[P]
                              & mwiGradientDirections.boundaryField()
                                [patchi][facei]
                            );
                    }
                }
            }
        }
        dPhi += dRhieChowCounter;

        vectorField momentumFluxResponse(mesh_.nCells(), vector::zero);
        forAll(nei, facei)
        {
            const label P = own[facei];
            const label N = nei[facei];
            const vector advectedU = legacyMomentumUpwind
                ? (kernelPhi[facei] >= 0 ? U[P] : U[N])
                : UTransportFace[facei];
            momentumFluxResponse[P] +=
                (advectedU - U[P])*dPhi[facei];
            momentumFluxResponse[N] -=
                (advectedU - U[N])*dPhi[facei];
        }
        forAll(mesh_.boundary(), patchi)
        {
            const fvPatch& patch = mesh_.boundary()[patchi];
            if (isA<processorFvPatch>(patch))
            {
                const tmp<vectorField> tUN =
                    U.boundaryField()[patchi].patchNeighbourField();
                const vectorField& UN = tUN();
                forAll(patch, facei)
                {
                    const label P = patch.faceCells()[facei];
                    const vector advectedU = legacyMomentumUpwind
                      ?
                        (
                            kernelPhi.boundaryField()[patchi][facei] >= 0
                          ? U[P] : UN[facei]
                        )
                      : UTransportFace.boundaryField()[patchi][facei];
                    momentumFluxResponse[P] +=
                        (advectedU - U[P])
                       *dPhi.boundaryField()[patchi][facei];
                }
            }
            else
            {
                forAll(patch, facei)
                {
                    const label P = patch.faceCells()[facei];
                    const vector transportedU = legacyMomentumUpwind
                      ? U.boundaryField()[patchi][facei]
                      : UTransportFace.boundaryField()[patchi][facei];
                    momentumFluxResponse[P] +=
                        (transportedU - U[P])
                       *dPhi.boundaryField()[patchi][facei];
                }
            }
        }

        scalar result = 0;
        if (globalCells_.isLocal(targetGlobal))
        {
            const label c = globalCells_.toLocal(targetGlobal);
            if (unknownCmpt < 3)
            {
                auto addMatrixResponse =
                [&]
                (
                    fvVectorMatrix& equation
                )
                {
                    scalar diag = equation.diag()[c];
                    forAll(equation.internalCoeffs(), patchi)
                    {
                        const labelUList& cells =
                            mesh_.boundary()[patchi].faceCells();
                        const Field<vector>& coeff =
                            equation.internalCoeffs()[patchi];
                        forAll(cells, fi)
                        {
                            if (cells[fi] == c)
                            {
                                diag += coeff[fi][equationCmpt];
                            }
                        }
                    }
                    result += diag*dU[c][equationCmpt];
                    forAll(nei, fi)
                    {
                        if (own[fi] == c)
                        {
                            result +=
                                equation.upper()[fi]
                               *dU[nei[fi]][equationCmpt];
                        }
                        else if (nei[fi] == c)
                        {
                            result +=
                                equation.lower()[fi]
                               *dU[own[fi]][equationCmpt];
                        }
                    }
                    forAll(mesh_.boundary(), patchi)
                    {
                        const fvPatch& patch = mesh_.boundary()[patchi];
                        if (!isA<processorFvPatch>(patch)) continue;
                        const Field<vector>& bc =
                            equation.boundaryCoeffs()[patchi];
                        forAll(patch, fi)
                        {
                            if (patch.faceCells()[fi] == c)
                            {
                                result -= bc[fi][equationCmpt]
                                   *remoteDU
                                    [
                                        patch.start()
                                      - mesh_.nInternalFaces()
                                      + fi
                                    ][equationCmpt];
                            }
                        }
                    }
                };
                addMatrixResponse(UEqn);
                addMatrixResponse(convectionCorrection);
            }
            result += momentumFluxResponse[c][equationCmpt];
            result += mesh_.V()[c]*tGradDP()[c][equationCmpt];
        }
        reduce(result, sumOp<scalar>());
        return result;
    };

    scalar maxUU = 0, maxUp = 0;
    if (Pstream::master())
        Info<< nl << "Finite-difference momentum Jacobian verification" << nl
            << "  selected global cell = " << targetGlobal
            << ", centre distance = " << sqrt(globalMin) << nl;

    for (direction eqCmpt = 0; eqCmpt < 3; ++eqCmpt)
    {
        const PetscInt row = dof(targetGlobal, eqCmpt);
        labelList localCols;
        if (Pstream::myProcNo() == targetProc)
        {
            labelHashSet columnSet;
            const PetscInt rows[2] = {row, dof(targetGlobal, 3)};
            for (label rowi = 0; rowi < 2; ++rowi)
            {
                PetscInt nCols = 0;
                const PetscInt* cols = nullptr;
                const PetscScalar* vals = nullptr;
                check
                (
                    MatGetRow(A, rows[rowi], &nCols, &cols, &vals),
                    "momentum Jacobian MatGetRow"
                );
                for (PetscInt i = 0; i < nCols; ++i)
                {
                    columnSet.insert(cols[i]);
                }
                check
                (
                    MatRestoreRow(A, rows[rowi], &nCols, &cols, &vals),
                    "momentum Jacobian MatRestoreRow"
                );
            }
            localCols = columnSet.toc();
        }
        List<labelList> all(Pstream::nProcs()); all[Pstream::myProcNo()] = localCols;
        Pstream::gatherList(all); Pstream::scatterList(all);
        const labelList cols(all[targetProc]);
        forAll(cols, i)
        {
            const PetscInt col = cols[i];
            const direction uCmpt = col % 4;
            const scalar eps = uCmpt < 3 ? jacobianVelocityEpsilon_ : jacobianPressureEpsilon_;
            const scalar fd =
                (response(col/4, uCmpt, eqCmpt, eps)
               - response(col/4, uCmpt, eqCmpt, -eps))/(2*eps);
            PetscScalar mv = 0;
            if (Pstream::myProcNo() == targetProc)
                check(MatGetValues(A, 1, &row, 1, &col, &mv), "momentum Jacobian MatGetValues");
            scalar assembled = mv; reduce(assembled, sumOp<scalar>());
            const scalar scale = max(mag(assembled), mag(fd));
            const scalar rel = scale < 1e-20 ? 0 : mag(assembled-fd)/scale;
            if (uCmpt < 3) maxUU=max(maxUU,rel); else maxUp=max(maxUp,rel);
            if (Pstream::master())
                Info<< "  " << (uCmpt < 3 ? "AUU" : "AUp") << " row=" << row
                    << " col=" << col << " matrix=" << assembled << " FD=" << fd
                    << " relErr=" << rel << nl;
        }
    }
    reduce(maxUU,maxOp<scalar>()); reduce(maxUp,maxOp<scalar>());
    if (Pstream::master())
        Info<< "  maximum relative error AUU = " << maxUU << nl
            << "  maximum relative error AUp = " << maxUp << nl << endl;
}


void petscUPCoupledSolver::verifyLinearPressureMWI
(
    const surfaceScalarField& rhorAUf
) const
{
    volScalarField pLinear
    (
        IOobject("pLinearMWITest", mesh_.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE),
        mesh_, dimensionedScalar("zero", dimPressure, 0)
    );
    forAll(pLinear, c) pLinear[c] = linearPressureGradient_ & mesh_.C()[c];
    forAll(mesh_.boundary(), patchi)
        pLinear.boundaryFieldRef()[patchi] ==
            (linearPressureGradient_ & mesh_.Cf().boundaryField()[patchi]);

    pLinear.correctBoundaryConditions();
    const volVectorField gp
    (
        IOobject("gradPLinearMWITest", mesh_.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE),
        fvc::grad(pLinear)
    );
    vectorField remoteC(mesh_.nFaces()-mesh_.nInternalFaces(), vector::zero);
    vectorField remoteGradP(remoteC.size(), vector::zero);
    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch = mesh_.boundary()[patchi];
        if (!isA<processorFvPatch>(patch)) continue;
        forAll(patch, fi)
        {
            const label bi=patch.start()-mesh_.nInternalFaces()+fi;
            const label P=patch.faceCells()[fi];
            remoteC[bi]=mesh_.C()[P];
            remoteGradP[bi]=gp[P];
        }
    }
    if (Pstream::parRun())
    {
        syncTools::swapBoundaryFaceList(mesh_, remoteC);
        syncTools::swapBoundaryFaceList(mesh_, remoteGradP);
    }

    scalar testMax[2][2]={{0,0},{0,0}};
    scalar scaleMax[2][2]={{0,0},{0,0}};
    const surfaceScalarField& nonOrthDeltaCoeffs =
        mesh_.nonOrthDeltaCoeffs();
    const surfaceVectorField& nonOrthCorrectionVectors =
        mesh_.nonOrthCorrectionVectors();
    auto testFace =
    [&]
    (
        const vector& CP, const vector& CQ,
        const vector& gradP, const vector& gradQ,
        const scalar weightP, const scalar coeff,
        const scalar deltaCoeff, const vector& gradientDirection,
        const label faceClass
    )
    {
        const vector d=CQ-CP;
        const scalar pressureJump=linearPressureGradient_&d;
        const scalar weightQ=1-weightP;

        // Test both the analytic gradient and the reconstructed cell
        // gradients using the same Gauss-linear face interpolation as the
        // production MWI kernel and its PETSc counterterm.
        const vector faceGradients[2]=
        {
            linearPressureGradient_,
            weightP*gradP + weightQ*gradQ
        };
        for (label test=0; test<2; ++test)
        {
            const scalar direct=deltaCoeff*pressureJump;
            const scalar defect=
                direct - (faceGradients[test]&gradientDirection);
            const scalar scale=mag(coeff*direct);
            const scalar error=mag(coeff*defect);
            testMax[test][faceClass]=max(testMax[test][faceClass],error);
            scaleMax[test][faceClass]=max(scaleMax[test][faceClass],scale);
        }
    };

    const labelUList& own=mesh_.owner();
    const labelUList& nei=mesh_.neighbour();
    const scalarField& weights=mesh_.weights().primitiveField();
    forAll(nei, fi)
    {
        const label P=own[fi], Q=nei[fi];
        testFace(mesh_.C()[P],mesh_.C()[Q],gp[P],gp[Q],
            weights[fi],rhorAUf[fi]*mesh_.magSf()[fi],
            nonOrthDeltaCoeffs[fi],
            mwiGradientDirection
            (
                mesh_.Sf()[fi],
                nonOrthCorrectionVectors[fi]
            ),0);
    }
    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch=mesh_.boundary()[patchi];
        if (!isA<processorFvPatch>(patch)) continue;
        const scalarField& wb=mesh_.weights().boundaryField()[patchi];
        forAll(patch, fi)
        {
            const label bi=patch.start()-mesh_.nInternalFaces()+fi;
            const label P=patch.faceCells()[fi];
            testFace(mesh_.C()[P],remoteC[bi],gp[P],remoteGradP[bi],
                wb[fi],rhorAUf.boundaryField()[patchi][fi]*mesh_.magSf().boundaryField()[patchi][fi],
                nonOrthDeltaCoeffs.boundaryField()[patchi][fi],
                mwiGradientDirection
                (
                    mesh_.Sf().boundaryField()[patchi][fi],
                    nonOrthCorrectionVectors.boundaryField()[patchi][fi]
                ),1);
        }
    }
    for (label test=0; test<2; ++test)
        for (label cls=0; cls<2; ++cls)
        {
            reduce(testMax[test][cls],maxOp<scalar>());
            reduce(scaleMax[test][cls],maxOp<scalar>());
        }
    if (Pstream::master())
    {
        Info<< nl << "Gauss-linear pressure-gradient MWI tests" << nl
            << "  gradient = " << linearPressureGradient_ << nl;
        const char* names[2]={"analytic","fvc::grad"};
        for (label test=0; test<2; ++test)
            Info<< "  " << names[test]
                << ": internal=" << testMax[test][0]/(scaleMax[test][0]+VSMALL)
                << ", processor=" << testMax[test][1]/(scaleMax[test][1]+VSMALL) << nl;
        Info<< endl;
    }
}


void petscUPCoupledSolver::verifyContinuityJacobian
(
    Mat A,
    const volVectorField& U,
    const volScalarField& p,
    const volScalarField& rho,
    const volScalarField& psi,
    const surfaceScalarField& rhoF,
    const surfaceScalarField& rhorAUf
) const
{
    const surfaceScalarField& nonOrthDeltaCoeffs =
        mesh_.nonOrthDeltaCoeffs();
    const surfaceVectorField mwiGradientDirections
    (
        IOobject
        (
            "mwiContinuityGradientDirections",
            p.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        mesh_.Sf()/mesh_.magSf() - mesh_.nonOrthCorrectionVectors()
    );
    scalar localMin = GREAT;
    label localCell = -1;
    forAll(mesh_.C(), celli)
    {
        const scalar d2 = magSqr(mesh_.C()[celli] - jacobianPoint_);
        if (d2 < localMin)
        {
            localMin = d2;
            localCell = celli;
        }
    }
    scalar globalMin = localMin;
    reduce(globalMin, minOp<scalar>());

    label targetGlobal = -1;
    if (localCell >= 0 && mag(localMin - globalMin) < SMALL)
    {
        targetGlobal = globalCell(localCell);
    }
    reduce(targetGlobal, maxOp<label>());
    const label targetProc = globalCells_.whichProcID(targetGlobal);
    const PetscInt targetRow = dof(targetGlobal, 3);
    auto verificationNormalVelocityResponds = [&](const label patchi)
    {
        return
            U.boundaryField()[patchi].type()
         == "pressureInletOutletVelocity"
         || normalVelocityRespondsToCell(patchi, U);
    };

    labelList localColumns;
    if (Pstream::myProcNo() == targetProc)
    {
        PetscInt nCols = 0;
        const PetscInt* cols = nullptr;
        const PetscScalar* vals = nullptr;
        check(MatGetRow(A, targetRow, &nCols, &cols, &vals), "Jacobian MatGetRow");
        localColumns.setSize(nCols);
        for (PetscInt i = 0; i < nCols; ++i)
        {
            localColumns[i] = cols[i];
        }
        check(MatRestoreRow(A, targetRow, &nCols, &cols, &vals), "Jacobian MatRestoreRow");
    }

    List<labelList> procColumns(Pstream::nProcs());
    procColumns[Pstream::myProcNo()] = localColumns;
    Pstream::gatherList(procColumns);
    Pstream::scatterList(procColumns);
    const labelList columns(procColumns[targetProc]);

    auto residualForPerturbation =
    [&]
    (
        const label perturbedGlobalCell,
        const direction cmpt,
        const scalar perturbation
    ) -> scalar
    {
        volVectorField dU
        (
            IOobject("jacobianDeltaU", p.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE),
            U
        );
        volScalarField dP
        (
            IOobject("jacobianDeltaP", p.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE),
            p
        );
        dU.primitiveFieldRef() = vector::zero;
        dP.primitiveFieldRef() = scalar(0);

        forAll(mesh_.boundary(), patchi)
        {
            if (U.boundaryField()[patchi].fixesValue())
            {
                dU.boundaryFieldRef()[patchi] == vector::zero;
            }
            if (p.boundaryField()[patchi].fixesValue())
            {
                dP.boundaryFieldRef()[patchi] == scalar(0);
            }
        }

        if (globalCells_.isLocal(perturbedGlobalCell))
        {
            const label celli = globalCells_.toLocal(perturbedGlobalCell);
            if (cmpt < 3)
            {
                dU[celli].component(cmpt) = perturbation;
            }
            else
            {
                dP[celli] = perturbation;
            }
        }
        dU.correctBoundaryConditions();
        dP.correctBoundaryConditions();

        surfaceScalarField dPhi
        (
            IOobject("jacobianDeltaPhiFD", p.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE),
            mesh_, dimensionedScalar("zero", rhoF.dimensions()*dimVelocity*dimArea, 0)
        );
        const labelUList& own=mesh_.owner();
        const labelUList& nei=mesh_.neighbour();
        const scalarField& weights=mesh_.weights().primitiveField();
        forAll(nei,fi)
        {
            const label P=own[fi],N=nei[fi];
            const scalar wP=weights[fi],wN=1-wP;
            const vector& SfF=mesh_.Sf()[fi];
            const ConvectiveFaceData C=convectiveFaceData
            (
                transonic_,U[P],U[N],p[P],p[N],rhoF[fi],
                psi[P],psi[N],wP,SfF
            );
            dPhi[fi]=C.rhoCoefficient*((wP*dU[P]+wN*dU[N])&SfF)
                +C.dFluxDpP*dP[P]+C.dFluxDpN*dP[N]
                -rhorAUf[fi]*mesh_.magSf()[fi]*nonOrthDeltaCoeffs[fi]
                 *(dP[N]-dP[P]);
        }
        vectorField remoteDU(mesh_.nFaces()-mesh_.nInternalFaces(),vector::zero);
        scalarField remoteDP(remoteDU.size(),0);
        forAll(mesh_.boundary(),patchi)
        {
            const fvPatch& patch=mesh_.boundary()[patchi];
            if(isA<processorFvPatch>(patch)) forAll(patch,fi)
            {
                const label bi=patch.start()-mesh_.nInternalFaces()+fi;
                const label P=patch.faceCells()[fi]; remoteDU[bi]=dU[P]; remoteDP[bi]=dP[P];
            }
        }
        if(Pstream::parRun())
        {
            syncTools::swapBoundaryFaceList(mesh_,remoteDU);
            syncTools::swapBoundaryFaceList(mesh_,remoteDP);
        }
        forAll(mesh_.boundary(), patchi)
        {
            const fvPatch& patch = mesh_.boundary()[patchi];
            if(isA<processorFvPatch>(patch))
            {
                const scalarField& wb=mesh_.weights().boundaryField()[patchi];
                const tmp<vectorField> tUN=U.boundaryField()[patchi].patchNeighbourField();
                const tmp<scalarField> tPN=p.boundaryField()[patchi].patchNeighbourField();
                const tmp<scalarField> tPsiN=psi.boundaryField()[patchi].patchNeighbourField();
                const tmp<scalarField> tRhoN=rho.boundaryField()[patchi].patchNeighbourField();
                forAll(patch,fi)
                {
                    const label bi=patch.start()-mesh_.nInternalFaces()+fi;
                    const label P=patch.faceCells()[fi]; const scalar wP=wb[fi],wN=1-wP;
                    const vector& SfF=mesh_.Sf().boundaryField()[patchi][fi];
                    const ConvectiveFaceData C=convectiveFaceData
                    (
                        transonic_,U[P],tUN()[fi],p[P],tPN()[fi],
                        rhoF.boundaryField()[patchi][fi],psi[P],tPsiN()[fi],wP,SfF
                    );
                    dPhi.boundaryFieldRef()[patchi][fi]=C.rhoCoefficient
                       *((wP*dU[P]+wN*remoteDU[bi])&SfF)
                       +C.dFluxDpP*dP[P]+C.dFluxDpN*remoteDP[bi]
                       -rhorAUf.boundaryField()[patchi][fi]*mesh_.magSf().boundaryField()[patchi][fi]
                        *nonOrthDeltaCoeffs.boundaryField()[patchi][fi]
                        *(remoteDP[bi]-dP[P]);
                }
            }
            else
            {
                forAll(patch,fi)
                {
                    const label P=patch.faceCells()[fi]; const vector SfB=mesh_.Sf().boundaryField()[patchi][fi];
                    scalar value=verificationNormalVelocityResponds(patchi)
                        ? rho.boundaryField()[patchi][fi]*(dU[P]&SfB) : 0;
                    if
                    (
                        !p.boundaryField()[patchi].fixesValue()
                     && !prescribedMassFlow_[patchi]
                    )
                        value+=psi.boundaryField()[patchi][fi]*dP[P]*(U.boundaryField()[patchi][fi]&SfB);
                    else if(verificationNormalVelocityResponds(patchi))
                    {
                        value+=rhorAUf.boundaryField()[patchi][fi]*mesh_.magSf().boundaryField()[patchi][fi]
                            *nonOrthDeltaCoeffs.boundaryField()[patchi][fi]*dP[P];
                    }
                    dPhi.boundaryFieldRef()[patchi][fi]=value;
                }
            }
        }

        const volVectorField dGradP
        (
            IOobject
            (
                "jacobianGradDeltaP",
                p.time().timeName(),
                mesh_,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            fvc::grad(dP)
        );
        surfaceScalarField dRhieChowCounter
        (
            IOobject
            (
                "jacobianRhieChowCounter",
                p.time().timeName(),
                mesh_,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            rhorAUf*mesh_.magSf()
           *(fvc::interpolate(dGradP) & mwiGradientDirections)
        );

        forAll(mesh_.boundary(), patchi)
        {
            const fvPatch& patch = mesh_.boundary()[patchi];
            if (!isA<processorFvPatch>(patch))
            {
                if
                (
                    !p.boundaryField()[patchi].fixesValue()
                 || !verificationNormalVelocityResponds(patchi)
                )
                {
                    dRhieChowCounter.boundaryFieldRef()[patchi] = scalar(0);
                }
                else
                {
                    forAll(patch, facei)
                    {
                        const label P = patch.faceCells()[facei];
                        dRhieChowCounter.boundaryFieldRef()[patchi][facei] =
                            rhorAUf.boundaryField()[patchi][facei]
                           *mesh_.magSf().boundaryField()[patchi][facei]
                           *
                            (
                                dGradP[P]
                              & mwiGradientDirections.boundaryField()
                                [patchi][facei]
                            );
                    }
                }
            }
        }
        dPhi += dRhieChowCounter;

        const volScalarField dResidual
        (
            IOobject("jacobianContinuityResidual", p.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE),
            fvc::div(dPhi)
        );
        scalar value = 0.0;
        if (globalCells_.isLocal(targetGlobal))
        {
            const label celli = globalCells_.toLocal(targetGlobal);
            value = mesh_.V()[celli]*dResidual[celli];
        }
        reduce(value, sumOp<scalar>());
        return value;
    };

    scalar maxRelApU = 0.0;
    scalar maxRelApp = 0.0;
    if (Pstream::master())
    {
        Info<< nl << "Finite-difference continuity Jacobian verification" << nl
            << "  requested point = " << jacobianPoint_ << nl
            << "  selected global cell = " << targetGlobal
            << ", centre distance = " << sqrt(globalMin) << nl
            << "  row = " << targetRow << nl;
    }

    forAll(columns, i)
    {
        const PetscInt col = columns[i];
        const label gCell = col/4;
        const direction cmpt = col % 4;
        const scalar eps = cmpt < 3
            ? jacobianVelocityEpsilon_ : jacobianPressureEpsilon_;
        const scalar plus = residualForPerturbation(gCell, cmpt, eps);
        const scalar minus = residualForPerturbation(gCell, cmpt, -eps);
        const scalar fd = (plus - minus)/(2*eps);

        PetscScalar matrixValue = 0.0;
        if (Pstream::myProcNo() == targetProc)
        {
            check
            (
                MatGetValues(A, 1, &targetRow, 1, &col, &matrixValue),
                "Jacobian MatGetValues"
            );
        }
        scalar assembled = matrixValue;
        reduce(assembled, sumOp<scalar>());
        const scalar absError = mag(assembled - fd);
        const scalar entryScale = max(mag(assembled), mag(fd));
        const scalar relError = entryScale < 1e-20
            ? 0.0 : absError/entryScale;
        if (cmpt < 3)
        {
            maxRelApU = max(maxRelApU, relError);
        }
        else
        {
            maxRelApp = max(maxRelApp, relError);
        }
        if (Pstream::master())
        {
            Info<< "  " << (cmpt < 3 ? "ApU" : "App")
                << " col=" << col << " (cell " << gCell
                << ", component " << cmpt << ") matrix=" << assembled
                << " FD=" << fd << " absErr=" << absError
                << " relErr=" << relError << nl;
        }
    }
    reduce(maxRelApU, maxOp<scalar>());
    reduce(maxRelApp, maxOp<scalar>());
    if (Pstream::master())
    {
        Info<< "  maximum relative error ApU = " << maxRelApU << nl
            << "  maximum relative error App = " << maxRelApp << nl << endl;
    }
}


label petscUPCoupledSolver::neighbourGlobalCell
(
    const label patchi,
    const label facei
) const
{
    const fvPatch& patch = mesh_.boundary()[patchi];
    const label bFacei = patch.start() - mesh_.nInternalFaces() + facei;
    const label globalNbr = neighbourGlobalCell_[bFacei];

    if (globalNbr < 0 || globalNbr >= globalCells_.size())
    {
        FatalErrorInFunction
            << "Invalid remote global cell " << globalNbr << " on patch "
            << patch.name() << " face " << facei << exit(FatalError);
    }
    return globalNbr;
}


bool petscUPCoupledSolver::normalVelocityRespondsToCell
(
    const label patchi,
    const volVectorField& U
) const
{
    const fvPatch& patch = mesh_.boundary()[patchi];
    const fvPatchVectorField& Up = U.boundaryField()[patchi];
    const word& fieldType = Up.type();

    // directionMixed reports fixesValue() even though
    // pressureInletOutletVelocity retains the internal-cell normal velocity
    // on both outflow and reverse flow.  Test this supported mixed condition
    // before rejecting genuinely prescribed velocities.
    if (fieldType == "pressureInletOutletVelocity")
    {
        return true;
    }

    // Prescribed velocities (including flowRateInletVelocity and noSlip) do
    // not respond to an internal-cell velocity correction.
    if (Up.fixesValue())
    {
        return false;
    }

    // Slip-family wall conditions remove the face-normal correction while
    // retaining tangential motion.  They are useful for inviscid nozzle
    // validation and must not be treated like zeroGradient velocity.
    if
    (
        fieldType == "slip"
     || fieldType == "partialSlip"
     || fieldType == "fixedNormalSlip"
    )
    {
        return false;
    }

    // These constraint patches project out the face-normal velocity.  Wedge
    // is symmetry-like for the axisymmetric wedge plane.
    const word& patchType = patch.type();
    if
    (
        patchType == "empty"
     || patchType == "wedge"
     || patchType == "symmetry"
     || patchType == "symmetryPlane"
     || fieldType == "empty"
     || fieldType == "wedge"
     || fieldType == "symmetry"
     || fieldType == "symmetryPlane"
    )
    {
        return false;
    }

    // zeroGradient and pressureInletOutletVelocity both retain the normal
    // internal-cell correction.  On reverse flow the latter fixes only the
    // tangential subspace, so its mass-flux derivative is unchanged.
    return true;
}


petscUPCoupledSolver::FaceFluxData
petscUPCoupledSolver::evaluateCoupledFace
(
    const point& CP,
    const point& CN,
    const vector& UP,
    const vector& UN,
    const scalar pP,
    const scalar pN,
    const scalar rhoP,
    const scalar rhoN,
    const scalar psiP,
    const scalar psiN,
    const vector& gradPP,
    const vector& gradPN,
    const scalar weightP,
    const vector& Sf,
    const scalar nonOrthDeltaCoeff,
    const vector& nonOrthCorrectionVector,
    const scalar rhorAUf
) const
{
    const scalar weightN = 1.0 - weightP;
    const scalar rhoF = weightP*rhoP + weightN*rhoN;
    const ConvectiveFaceData C = convectiveFaceData
    (
        transonic_, UP, UN, pP, pN, rhoF, psiP, psiN, weightP, Sf
    );

    const scalar area = mag(Sf);
    const vector gradientDirection =
        mwiGradientDirection(Sf, nonOrthCorrectionVector);
    const scalar pressureDifference = mwiPressureDefect
    (
        pP,
        pN,
        gradPP,
        gradPN,
        weightP,
        nonOrthDeltaCoeff,
        gradientDirection
    );

    FaceFluxData F;
    F.phiConv = C.flux;
    F.phiMWI = -rhorAUf*area*pressureDifference;
    F.phi = F.phiConv + F.phiMWI;

    // rho, psi, gradients, weights and momentum coefficient are frozen in
    // one PETSc linearisation.  In transonic mode C supplies OpenFOAM's
    // upwind fvm::div(phid,p) pressure coefficients and the matching
    // velocity coefficient of the complete split flux.
    F.dPhi_dUP = C.rhoCoefficient*weightP*Sf;
    F.dPhi_dUN = C.rhoCoefficient*weightN*Sf;
    F.dPhi_dpDensityP = C.dFluxDpP;
    F.dPhi_dpDensityN = C.dFluxDpN;
    F.dPhi_dpMWIP = rhorAUf*area*nonOrthDeltaCoeff;
    F.dPhi_dpMWIN = -F.dPhi_dpMWIP;
    return F;
}


void petscUPCoupledSolver::addMomentum(Mat A, fvVectorMatrix& eqn) const
{
    const scalarField& d = eqn.diag();
    const scalarField& upper = eqn.upper();
    const scalarField& lower = eqn.lower();
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();

    for (direction cmpt = 0; cmpt < vector::nComponents; ++cmpt)
    {
        scalarField boundaryDiag(mesh_.nCells(), 0.0);
        forAll(eqn.internalCoeffs(), patchi)
        {
            const labelUList& cells = mesh_.boundary()[patchi].faceCells();
            const Field<vector>& coeffs = eqn.internalCoeffs()[patchi];
            forAll(cells, facei)
            {
                boundaryDiag[cells[facei]] += coeffs[facei].component(cmpt);
            }
        }

        forAll(d, celli)
        {
            const PetscScalar value = d[celli] + boundaryDiag[celli];
            const PetscInt row = dof(globalCell(celli), cmpt);
            check(MatSetValue(A, row, row, value, ADD_VALUES), "momentum diagonal");
        }

        forAll(neighbour, facei)
        {
            const PetscInt P = dof(globalCell(owner[facei]), cmpt);
            const PetscInt N = dof(globalCell(neighbour[facei]), cmpt);
            check(MatSetValue(A, P, N, upper[facei], ADD_VALUES), "momentum upper");
            check(MatSetValue(A, N, P, lower[facei], ADD_VALUES), "momentum lower");
        }

        forAll(mesh_.boundary(), patchi)
        {
            const fvPatch& patch = mesh_.boundary()[patchi];
            if (!isA<processorFvPatch>(patch))
            {
                continue;
            }

            const Field<vector>& coeffs = eqn.boundaryCoeffs()[patchi];
            forAll(patch, facei)
            {
                const label P = patch.faceCells()[facei];
                check
                (
                    MatSetValue
                    (
                        A,
                        dof(globalCell(P), cmpt),
                        dof(neighbourGlobalCell(patchi, facei), cmpt),
                        -coeffs[facei].component(cmpt),
                        ADD_VALUES
                    ),
                    "momentum processor interface"
                );
            }
        }
    }
}


void petscUPCoupledSolver::addScalarMatrix(Mat A, fvScalarMatrix& eqn) const
{
    const scalarField& d = eqn.diag();
    const scalarField& upper = eqn.upper();
    const scalarField& lower = eqn.lower();
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();

    scalarField boundaryDiag(mesh_.nCells(), 0.0);
    forAll(eqn.internalCoeffs(), patchi)
    {
        const labelUList& cells = mesh_.boundary()[patchi].faceCells();
        const Field<scalar>& coeffs = eqn.internalCoeffs()[patchi];
        forAll(cells, facei)
        {
            boundaryDiag[cells[facei]] += coeffs[facei];
        }
    }

    forAll(d, celli)
    {
        const PetscInt row = pr(celli);
        check
        (
            MatSetValue(A, row, row, d[celli] + boundaryDiag[celli], ADD_VALUES),
            "pressure diagonal"
        );
    }

    forAll(neighbour, facei)
    {
        const PetscInt P = pr(owner[facei]);
        const PetscInt N = pr(neighbour[facei]);
        check(MatSetValue(A, P, N, upper[facei], ADD_VALUES), "pressure upper");
        check(MatSetValue(A, N, P, lower[facei], ADD_VALUES), "pressure lower");
    }


    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch = mesh_.boundary()[patchi];
        if (!isA<processorFvPatch>(patch))
        {
            continue;
        }

        const Field<scalar>& coeffs = eqn.boundaryCoeffs()[patchi];
        forAll(patch, facei)
        {
            const label P = patch.faceCells()[facei];
            check
            (
                MatSetValue
                (
                    A,
                    pr(P),
                    dof(neighbourGlobalCell(patchi, facei), 3),
                    -coeffs[facei],
                    ADD_VALUES
                ),
                "pressure processor interface"
            );
        }
    }
}


void petscUPCoupledSolver::addPressureGradient
(
    Mat A,
    const volScalarField& p
) const
{
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();
    const vectorField& Sf = mesh_.Sf().primitiveField();
    const scalarField& w = mesh_.weights().primitiveField();

    forAll(neighbour, facei)
    {
        const label P = owner[facei];
        const label N = neighbour[facei];
        const scalar wP = w[facei];
        const scalar wN = 1.0 - wP;

        for (direction cmpt = 0; cmpt < vector::nComponents; ++cmpt)
        {
            const PetscInt rowP = dof(globalCell(P), cmpt);
            const PetscInt rowN = dof(globalCell(N), cmpt);
            check(MatSetValue(A, rowP, pr(P),  Sf[facei][cmpt]*wP, ADD_VALUES), "grad P-P");
            check(MatSetValue(A, rowP, pr(N),  Sf[facei][cmpt]*wN, ADD_VALUES), "grad P-N");
            check(MatSetValue(A, rowN, pr(P), -Sf[facei][cmpt]*wP, ADD_VALUES), "grad N-P");
            check(MatSetValue(A, rowN, pr(N), -Sf[facei][cmpt]*wN, ADD_VALUES), "grad N-N");
        }
    }

    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch = mesh_.boundary()[patchi];
        if (isA<processorFvPatch>(patch))
        {
            const scalarField& wb = mesh_.weights().boundaryField()[patchi];
            forAll(patch, facei)
            {
                const label P = patch.faceCells()[facei];
                const label gN = neighbourGlobalCell(patchi, facei);
                const vector& Sfb = mesh_.Sf().boundaryField()[patchi][facei];
                const scalar wP = wb[facei];
                const scalar wN = 1.0 - wP;
                for (direction cmpt = 0; cmpt < vector::nComponents; ++cmpt)
                {
                    const PetscInt row = dof(globalCell(P), cmpt);
                    check(MatSetValue(A, row, pr(P), Sfb[cmpt]*wP, ADD_VALUES), "grad processor local");
                    check(MatSetValue(A, row, dof(gN, 3), Sfb[cmpt]*wN, ADD_VALUES), "grad processor remote");
                }
            }
        }
        else if (!p.boundaryField()[patchi].fixesValue())
        {
            forAll(patch, facei)
            {
                const label P = patch.faceCells()[facei];
                const vector& Sfb = mesh_.Sf().boundaryField()[patchi][facei];
                for (direction cmpt = 0; cmpt < vector::nComponents; ++cmpt)
                {
                    check
                    (
                        MatSetValue(A, dof(globalCell(P), cmpt), pr(P), Sfb[cmpt], ADD_VALUES),
                        "grad boundary"
                    );
                }
            }
        }
    }
}


void petscUPCoupledSolver::addContinuityVelocity
(
    Mat A,
    const volScalarField& rho,
    const volVectorField& U
) const
{
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();
    const vectorField& Sf = mesh_.Sf().primitiveField();
    const scalarField& w = mesh_.weights().primitiveField();
    const surfaceScalarField rhoF("rhoF", fvc::interpolate(rho));

    forAll(neighbour, facei)
    {
        const label P = owner[facei];
        const label N = neighbour[facei];
        const scalar wP = w[facei];
        const scalar wN = 1.0 - wP;

        for (direction cmpt = 0; cmpt < vector::nComponents; ++cmpt)
        {
            const PetscInt colP = dof(globalCell(P), cmpt);
            const PetscInt colN = dof(globalCell(N), cmpt);
            const scalar cP = rhoF[facei]*Sf[facei][cmpt]*wP;
            const scalar cN = rhoF[facei]*Sf[facei][cmpt]*wN;
            check(MatSetValue(A, pr(P), colP,  cP, ADD_VALUES), "div P-P");
            check(MatSetValue(A, pr(P), colN,  cN, ADD_VALUES), "div P-N");
            check(MatSetValue(A, pr(N), colP, -cP, ADD_VALUES), "div N-P");
            check(MatSetValue(A, pr(N), colN, -cN, ADD_VALUES), "div N-N");
        }
    }

    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch = mesh_.boundary()[patchi];
        if (isA<processorFvPatch>(patch))
        {
            const scalarField& wb = mesh_.weights().boundaryField()[patchi];
            forAll(patch, facei)
            {
                const label P = patch.faceCells()[facei];
                const label gN = neighbourGlobalCell(patchi, facei);
                const vector& Sfb = mesh_.Sf().boundaryField()[patchi][facei];
                const scalar rhob = rhoF.boundaryField()[patchi][facei];
                const scalar wP = wb[facei];
                const scalar wN = 1.0 - wP;
                for (direction cmpt = 0; cmpt < vector::nComponents; ++cmpt)
                {
                    check(MatSetValue(A, pr(P), dof(globalCell(P), cmpt), rhob*Sfb[cmpt]*wP, ADD_VALUES), "div processor local");
                    check(MatSetValue(A, pr(P), dof(gN, cmpt), rhob*Sfb[cmpt]*wN, ADD_VALUES), "div processor remote");
                }
            }
        }
        else if (normalVelocityRespondsToCell(patchi, U))
        {
            forAll(patch, facei)
            {
                const label P = patch.faceCells()[facei];
                const vector& Sfb = mesh_.Sf().boundaryField()[patchi][facei];
                const scalar rhob = rhoF.boundaryField()[patchi][facei];
                for (direction cmpt = 0; cmpt < vector::nComponents; ++cmpt)
                {
                    check
                    (
                        MatSetValue(A, pr(P), dof(globalCell(P), cmpt), rhob*Sfb[cmpt], ADD_VALUES),
                        "div boundary"
                    );
                }
            }
        }
    }
}


void petscUPCoupledSolver::addMWIPressureGradientResponse
(
    Mat A,
    const volScalarField& p,
    const volVectorField& U,
    const surfaceScalarField& rhorAUf,
    const surfaceScalarField& kernelPhi,
    const surfaceVectorField& UTransportFace
) const
{
    const bool legacyMomentumUpwind =
        isLegacyBoundedGaussUpwind(mesh_, "div(phi,U)");
    const label n = mesh_.nCells();
    const PetscInt globalN = globalCells_.size();

    // G maps pressure corrections to the exact internal-cell Gauss-linear
    // gradient used by fvc::grad(p).  B maps those gradients to the MWI
    // counter-flux contribution in scalar continuity rows.  Their product is
    // mapped back to interleaved rows below and supplies the otherwise missing
    // two-ring pressure stencil.
    if (!mwiGradientInitialized_)
    {
        check
        (
            MatCreateAIJ
            (
                PETSC_COMM_WORLD,
                3*n,
                n,
                3*globalN,
                globalN,
                8,
                nullptr,
                8,
                nullptr,
                &mwiGradient_
            ),
            "MatCreateAIJ cached MWI gradient"
        );
        check
        (
            MatCreateAIJ
            (
                PETSC_COMM_WORLD,
                n,
                3*n,
                globalN,
                3*globalN,
                32,
                nullptr,
                16,
                nullptr,
                &mwiProjection_
            ),
            "MatCreateAIJ cached MWI projection"
        );
        check
        (
            MatCreateAIJ
            (
                PETSC_COMM_WORLD,
                3*n,
                3*n,
                3*globalN,
                3*globalN,
                32,
                nullptr,
                16,
                nullptr,
                &mwiMomentumProjection_
            ),
            "MatCreateAIJ cached MWI momentum projection"
        );
    }
    else
    {
        check(MatZeroEntries(mwiProjection_), "MatZeroEntries cached MWI projection");
        check
        (
            MatZeroEntries(mwiMomentumProjection_),
            "MatZeroEntries cached MWI momentum projection"
        );
    }

    Mat G = mwiGradient_;
    Mat B = mwiProjection_;
    Mat BU = mwiMomentumProjection_;

    auto gradientRow = [](const label globalCelli, const direction cmpt)
    {
        return PetscInt(3*globalCelli + cmpt);
    };

    auto addGradientCoefficient =
    [&]
    (
        const label rowCell,
        const label pressureCell,
        const vector& coefficient
    )
    {
        if (mwiGradientInitialized_)
        {
            return;
        }
        for (direction cmpt = 0; cmpt < vector::nComponents; ++cmpt)
        {
            check
            (
                MatSetValue
                (
                    G,
                    gradientRow(rowCell, cmpt),
                    pressureCell,
                    coefficient[cmpt],
                    ADD_VALUES
                ),
                "MWI gradient coefficient"
            );
        }
    };

    auto addResidualGradientCoefficient =
    [&]
    (
        const label rowCell,
        const scalar sign,
        const label gradientCell,
        const scalar weight,
        const vector& fluxCoefficient,
        const vector& transportedDifference
    )
    {
        const PetscInt globalRowCell = rowCell;
        for (direction gradCmpt = 0; gradCmpt < vector::nComponents; ++gradCmpt)
        {
            const scalar continuityCoefficient =
                sign*weight*fluxCoefficient[gradCmpt];
            const PetscInt column = gradientRow(gradientCell, gradCmpt);
            check
            (
                MatSetValue
                (
                    B,
                    globalRowCell,
                    column,
                    continuityCoefficient,
                    ADD_VALUES
                ),
                "MWI continuity gradient response"
            );

            for
            (
                direction equationCmpt = 0;
                equationCmpt < vector::nComponents;
                ++equationCmpt
            )
            {
                check
                (
                    MatSetValue
                    (
                        BU,
                        3*globalRowCell + equationCmpt,
                        column,
                        transportedDifference[equationCmpt]
                       *continuityCoefficient,
                        ADD_VALUES
                    ),
                    "MWI momentum gradient response"
                );
            }
        }
    };

    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();
    const scalarField& weights = mesh_.weights().primitiveField();
    const surfaceVectorField& nonOrthCorrectionVectors =
        mesh_.nonOrthCorrectionVectors();
    const vectorField& Sf = mesh_.Sf().primitiveField();
    const scalarField& magSf = mesh_.magSf().primitiveField();
    const scalarField& V = mesh_.V();

    forAll(neighbour, facei)
    {
        const label P = owner[facei];
        const label N = neighbour[facei];
        const label gP = globalCell(P);
        const label gN = globalCell(N);
        const scalar wP = weights[facei];
        const scalar wN = 1.0 - wP;

        addGradientCoefficient(gP, gP, wP*Sf[facei]/V[P]);
        addGradientCoefficient(gP, gN, wN*Sf[facei]/V[P]);
        addGradientCoefficient(gN, gP, -wP*Sf[facei]/V[N]);
        addGradientCoefficient(gN, gN, -wN*Sf[facei]/V[N]);

        const vector gradientDirection = mwiGradientDirection
        (
            Sf[facei],
            nonOrthCorrectionVectors[facei]
        );
        const vector fluxCoefficient =
            rhorAUf[facei]*magSf[facei]*gradientDirection;
        const vector advectedU = legacyMomentumUpwind
            ? (kernelPhi[facei] >= 0 ? U[P] : U[N])
            : UTransportFace[facei];
        addResidualGradientCoefficient
        (
            gP, 1.0, gP, wP, fluxCoefficient, advectedU - U[P]
        );
        addResidualGradientCoefficient
        (
            gP, 1.0, gN, wN, fluxCoefficient, advectedU - U[P]
        );
        addResidualGradientCoefficient
        (
            gN, -1.0, gP, wP, fluxCoefficient, advectedU - U[N]
        );
        addResidualGradientCoefficient
        (
            gN, -1.0, gN, wN, fluxCoefficient, advectedU - U[N]
        );
    }

    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch = mesh_.boundary()[patchi];
        const vectorField& SfB = mesh_.Sf().boundaryField()[patchi];
        if (isA<processorFvPatch>(patch))
        {
            const scalarField& wB = mesh_.weights().boundaryField()[patchi];
            const tmp<vectorField> tUN =
                U.boundaryField()[patchi].patchNeighbourField();
            const vectorField& UN = tUN();
            forAll(patch, facei)
            {
                const label P = patch.faceCells()[facei];
                const label gP = globalCell(P);
                const label gN = neighbourGlobalCell(patchi, facei);
                const scalar wP = wB[facei];
                const scalar wN = 1.0 - wP;

                addGradientCoefficient(gP, gP, wP*SfB[facei]/V[P]);
                addGradientCoefficient(gP, gN, wN*SfB[facei]/V[P]);

                const vector gradientDirection = mwiGradientDirection
                (
                    SfB[facei],
                    nonOrthCorrectionVectors.boundaryField()[patchi][facei]
                );
                const vector fluxCoefficient =
                    rhorAUf.boundaryField()[patchi][facei]
                   *mesh_.magSf().boundaryField()[patchi][facei]
                   *gradientDirection;
                const vector advectedU = legacyMomentumUpwind
                  ?
                    (
                        kernelPhi.boundaryField()[patchi][facei] >= 0
                      ? U[P] : UN[facei]
                    )
                  : UTransportFace.boundaryField()[patchi][facei];
                addResidualGradientCoefficient
                (
                    gP, 1.0, gP, wP, fluxCoefficient, advectedU - U[P]
                );
                addResidualGradientCoefficient
                (
                    gP, 1.0, gN, wN, fluxCoefficient, advectedU - U[P]
                );
            }
        }
        else
        {
            forAll(patch, facei)
            {
                const label P = patch.faceCells()[facei];
                const label gP = globalCell(P);
                if (!p.boundaryField()[patchi].fixesValue())
                {
                    addGradientCoefficient(gP, gP, SfB[facei]/V[P]);
                }

                if
                (
                    p.boundaryField()[patchi].fixesValue()
                 && normalVelocityRespondsToCell(patchi, U)
                )
                {
                    const vector gradientDirection = mwiGradientDirection
                    (
                        SfB[facei],
                        nonOrthCorrectionVectors.boundaryField()[patchi][facei]
                    );
                    const vector fluxCoefficient =
                        rhorAUf.boundaryField()[patchi][facei]
                       *mesh_.magSf().boundaryField()[patchi][facei]
                       *gradientDirection;
                    const vector& advectedU =
                        U.boundaryField()[patchi][facei];
                    addResidualGradientCoefficient
                    (
                        gP,
                        1.0,
                        gP,
                        1.0,
                        fluxCoefficient,
                        advectedU - U[P]
                    );
                }
            }
        }
    }

    if (!mwiGradientInitialized_)
    {
        check(MatAssemblyBegin(G, MAT_FINAL_ASSEMBLY), "MWI gradient assembly begin");
        check(MatAssemblyEnd(G, MAT_FINAL_ASSEMBLY), "MWI gradient assembly end");
        mwiGradientInitialized_ = true;
    }
    check(MatAssemblyBegin(B, MAT_FINAL_ASSEMBLY), "MWI projection assembly begin");
    check(MatAssemblyEnd(B, MAT_FINAL_ASSEMBLY), "MWI projection assembly end");
    check
    (
        MatAssemblyBegin(BU, MAT_FINAL_ASSEMBLY),
        "MWI momentum projection assembly begin"
    );
    check
    (
        MatAssemblyEnd(BU, MAT_FINAL_ASSEMBLY),
        "MWI momentum projection assembly end"
    );

    if (!mwiProductSymbolicInitialized_)
    {
        check
        (
            MatMatMult
            (
                B,
                G,
                MAT_INITIAL_MATRIX,
                PETSC_DEFAULT,
                &mwiProduct_
            ),
            "MWI B*G initial"
        );

        mwiProductSymbolicInitialized_ = true;
    }
    else
    {
        check
        (
            MatMatMult
            (
                B,
                G,
                MAT_REUSE_MATRIX,
                PETSC_DEFAULT,
                &mwiProduct_
            ),
            "MWI B*G numeric reuse"
        );
    }

    if (!mwiMomentumProductSymbolicInitialized_)
    {
        check
        (
            MatMatMult
            (
                BU,
                G,
                MAT_INITIAL_MATRIX,
                PETSC_DEFAULT,
                &mwiMomentumProduct_
            ),
            "MWI BU*G initial"
        );
        mwiMomentumProductSymbolicInitialized_ = true;
    }
    else
    {
        check
        (
            MatMatMult
            (
                BU,
                G,
                MAT_REUSE_MATRIX,
                PETSC_DEFAULT,
                &mwiMomentumProduct_
            ),
            "MWI BU*G numeric reuse"
        );
    }

    PetscInt rowStart = 0;
    PetscInt rowEnd = 0;
    check
    (
        MatGetOwnershipRange(mwiProduct_, &rowStart, &rowEnd),
        "MWI B*G ownership"
    );
    for (PetscInt row = rowStart; row < rowEnd; ++row)
    {
        PetscInt nColumns = 0;
        const PetscInt* columns = nullptr;
        const PetscScalar* values = nullptr;
        check
        (
            MatGetRow(mwiProduct_, row, &nColumns, &columns, &values),
            "MWI B*G get row"
        );
        for (PetscInt i = 0; i < nColumns; ++i)
        {
            check
            (
                MatSetValue
                (
                    A,
                    4*row + 3,
                    4*columns[i] + 3,
                    values[i],
                    ADD_VALUES
                ),
                "MWI B*G insert"
            );
        }
        check
        (
            MatRestoreRow(mwiProduct_, row, &nColumns, &columns, &values),
            "MWI B*G restore row"
        );
    }

    check
    (
        MatGetOwnershipRange(mwiMomentumProduct_, &rowStart, &rowEnd),
        "MWI BU*G ownership"
    );
    for (PetscInt row = rowStart; row < rowEnd; ++row)
    {
        PetscInt nColumns = 0;
        const PetscInt* columns = nullptr;
        const PetscScalar* values = nullptr;
        check
        (
            MatGetRow
            (
                mwiMomentumProduct_,
                row,
                &nColumns,
                &columns,
                &values
            ),
            "MWI BU*G get row"
        );
        const PetscInt momentumCell = row/3;
        const PetscInt equationCmpt = row%3;
        for (PetscInt i = 0; i < nColumns; ++i)
        {
            check
            (
                MatSetValue
                (
                    A,
                    4*momentumCell + equationCmpt,
                    4*columns[i] + 3,
                    values[i],
                    ADD_VALUES
                ),
                "MWI BU*G insert"
            );
        }
        check
        (
            MatRestoreRow
            (
                mwiMomentumProduct_,
                row,
                &nColumns,
                &columns,
                &values
            ),
            "MWI BU*G restore row"
        );
    }

}


void petscUPCoupledSolver::solve
(
    fvVectorMatrix& UEqn,
    volVectorField& U,
    volScalarField& p,
    const volScalarField& rho,
    const volScalarField& psi,
    surfaceScalarField& phi,
    const volScalarField& rAU,
    const label refCell
) const
{
    const label n = mesh_.nCells();
    const bool legacyMomentumUpwind =
        isLegacyBoundedGaussUpwind(mesh_, "div(phi,U)");
    const bool deferredMomentumConvection =
        divSchemeStartsWith(mesh_, "div(phi,U)", "bounded")
     && !legacyMomentumUpwind;
    initializeCoupledCache();
    Mat A = coupledA_;
    Vec b = coupledB_;
    Vec dx = coupledDx_;
    KSP ksp = coupledKsp_;
    check(MatZeroEntries(coupledA_), "MatZeroEntries cached coupled matrix");
    check(VecSet(coupledB_, 0.0), "VecSet cached coupled RHS");
    check(VecSet(coupledDx_, 0.0), "VecSet cached coupled increment");

    PetscInt rowStart = -1;
    PetscInt rowEnd = -1;
    check(MatGetOwnershipRange(A, &rowStart, &rowEnd), "MatGetOwnershipRange");
    addMomentum(A, UEqn);
    addPressureGradient(A, p);

    // The caller forms rAU from the momentum diagonal with the bounded
    // continuity-defect contribution removed.  Keep rho current here so the
    // MWI coefficient and convective continuity flux use the same EOS state.
    const surfaceScalarField rhorAUf("rhorAUf", fvc::interpolate(rho*rAU));
    const tmp<volVectorField> tGradP = fvc::grad(p);
    const volVectorField& gradP = tGradP();
    const surfaceScalarField& nonOrthDeltaCoeffs =
        mesh_.nonOrthDeltaCoeffs();
    const surfaceVectorField& nonOrthCorrectionVectors =
        mesh_.nonOrthCorrectionVectors();

    surfaceScalarField kernelPhi
    (
        IOobject("kernelPhi", p.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE),
        phi
    );
    surfaceScalarField phiConv
    (
        IOobject("phiConv", p.time().timeName(), mesh_, IOobject::NO_READ, IOobject::AUTO_WRITE),
        phi
    );
    surfaceScalarField phiMWI
    (
        IOobject("phiMWI", p.time().timeName(), mesh_, IOobject::NO_READ, IOobject::AUTO_WRITE),
        phi
    );
    kernelPhi = dimensionedScalar("zero", phi.dimensions(), 0);
    phiConv = dimensionedScalar("zero", phi.dimensions(), 0);
    phiMWI = dimensionedScalar("zero", phi.dimensions(), 0);

    // bounded fvm::div supplies phi*delta(U_adv-U_cell).  Add the
    // complementary (U_adv-U_cell)*delta(phi) response to the momentum rows.
    // The upwind selector is frozen at the current kernel flux, as is
    // customary at a flux reversal.
    auto addMomentumFluxResponse =
    [&]
    (
        const label gP,
        const label gN,
        const vector& rowUP,
        const vector& rowUN,
        const vector& advectedU,
        const FaceFluxData& F,
        const bool addNeighbourRow
    )
    {
        for
        (
            direction equationCmpt = 0;
            equationCmpt < vector::nComponents;
            ++equationCmpt
        )
        {
            const scalar transportedValueP =
                advectedU[equationCmpt] - rowUP[equationCmpt];
            const scalar transportedValueN =
                advectedU[equationCmpt] - rowUN[equationCmpt];
            const PetscInt rowP = dof(gP, equationCmpt);
            const PetscInt rowN = dof(gN, equationCmpt);

            for
            (
                direction variableCmpt = 0;
                variableCmpt < vector::nComponents;
                ++variableCmpt
            )
            {
                const scalar coefficientP =
                    transportedValueP*F.dPhi_dUP[variableCmpt];
                const scalar coefficientN =
                    transportedValueP*F.dPhi_dUN[variableCmpt];
                check
                (
                    MatSetValue
                    (
                        A,
                        rowP,
                        dof(gP, variableCmpt),
                        coefficientP,
                        ADD_VALUES
                    ),
                    "momentum flux response PP"
                );
                check
                (
                    MatSetValue
                    (
                        A,
                        rowP,
                        dof(gN, variableCmpt),
                        coefficientN,
                        ADD_VALUES
                    ),
                    "momentum flux response PN"
                );
                if (addNeighbourRow)
                {
                    check
                    (
                        MatSetValue
                        (
                            A,
                            rowN,
                            dof(gP, variableCmpt),
                            -transportedValueN
                            *F.dPhi_dUP[variableCmpt],
                            ADD_VALUES
                        ),
                        "momentum flux response NP"
                    );
                    check
                    (
                        MatSetValue
                        (
                            A,
                            rowN,
                            dof(gN, variableCmpt),
                            -transportedValueN
                            *F.dPhi_dUN[variableCmpt],
                            ADD_VALUES
                        ),
                        "momentum flux response NN"
                    );
                }
            }

            const scalar pressureCoefficientP =
                transportedValueP*F.dPhi_dpP();
            const scalar pressureCoefficientN =
                transportedValueP*F.dPhi_dpN();
            check
            (
                MatSetValue
                (
                    A,
                    rowP,
                    dof(gP, 3),
                    pressureCoefficientP,
                    ADD_VALUES
                ),
                "momentum flux pressure response PP"
            );
            check
            (
                MatSetValue
                (
                    A,
                    rowP,
                    dof(gN, 3),
                    pressureCoefficientN,
                    ADD_VALUES
                ),
                "momentum flux pressure response PN"
            );
            if (addNeighbourRow)
            {
                check
                (
                    MatSetValue
                    (
                        A,
                        rowN,
                        dof(gP, 3),
                        -transportedValueN*F.dPhi_dpP(),
                        ADD_VALUES
                    ),
                    "momentum flux pressure response NP"
                );
                check
                (
                    MatSetValue
                    (
                        A,
                        rowN,
                        dof(gN, 3),
                        -transportedValueN*F.dPhi_dpN(),
                        ADD_VALUES
                    ),
                    "momentum flux pressure response NN"
                );
            }
        }
    };

    const labelUList& faceOwner = mesh_.owner();
    const labelUList& faceNeighbour = mesh_.neighbour();
    const scalarField& faceWeights = mesh_.weights().primitiveField();
    forAll(faceNeighbour, facei)
    {
        const label P=faceOwner[facei], N=faceNeighbour[facei];
        const FaceFluxData F=evaluateCoupledFace
        (
            mesh_.C()[P],mesh_.C()[N],U[P],U[N],p[P],p[N],
            rho[P],rho[N],psi[P],psi[N],gradP[P],gradP[N],
            faceWeights[facei],mesh_.Sf()[facei],
            nonOrthDeltaCoeffs[facei],
            nonOrthCorrectionVectors[facei],rhorAUf[facei]
        );
        kernelPhi[facei]=F.phi;
        phiConv[facei]=F.phiConv;
        phiMWI[facei]=F.phiMWI;
        if (legacyMomentumUpwind || deferredMomentumConvection)
        {
            const vector advectedU = F.phi >= 0 ? U[P] : U[N];
            addMomentumFluxResponse
            (
                globalCell(P),
                globalCell(N),
                U[P],
                U[N],
                advectedU,
                F,
                true
            );
        }
        for (direction cmpt=0; cmpt<3; ++cmpt)
        {
            check(MatSetValue(A,pr(P),dof(globalCell(P),cmpt), F.dPhi_dUP[cmpt],ADD_VALUES),"kernel ApU PP");
            check(MatSetValue(A,pr(P),dof(globalCell(N),cmpt), F.dPhi_dUN[cmpt],ADD_VALUES),"kernel ApU PN");
            check(MatSetValue(A,pr(N),dof(globalCell(P),cmpt),-F.dPhi_dUP[cmpt],ADD_VALUES),"kernel ApU NP");
            check(MatSetValue(A,pr(N),dof(globalCell(N),cmpt),-F.dPhi_dUN[cmpt],ADD_VALUES),"kernel ApU NN");
        }
        check(MatSetValue(A,pr(P),pr(P), F.dPhi_dpP(),ADD_VALUES),"kernel App PP");
        check(MatSetValue(A,pr(P),pr(N), F.dPhi_dpN(),ADD_VALUES),"kernel App PN");
        check(MatSetValue(A,pr(N),pr(P),-F.dPhi_dpP(),ADD_VALUES),"kernel App NP");
        check(MatSetValue(A,pr(N),pr(N),-F.dPhi_dpN(),ADD_VALUES),"kernel App NN");

    }

    vectorField remoteC(mesh_.nFaces()-mesh_.nInternalFaces(),vector::zero);
    vectorField remoteU(remoteC.size(),vector::zero);
    vectorField remoteGradP(remoteC.size(),vector::zero);
    scalarField remoteP(remoteC.size(),0), remoteRho(remoteC.size(),0), remotePsi(remoteC.size(),0);
    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch=mesh_.boundary()[patchi];
        if (!isA<processorFvPatch>(patch)) continue;
        forAll(patch,fi)
        {
            const label bi=patch.start()-mesh_.nInternalFaces()+fi;
            const label P=patch.faceCells()[fi];
            remoteC[bi]=mesh_.C()[P]; remoteU[bi]=U[P]; remoteP[bi]=p[P];
            remoteRho[bi]=rho[P]; remotePsi[bi]=psi[P]; remoteGradP[bi]=gradP[P];
        }
    }
    if (Pstream::parRun())
    {
        syncTools::swapBoundaryFaceList(mesh_,remoteC);
        syncTools::swapBoundaryFaceList(mesh_,remoteU);
        syncTools::swapBoundaryFaceList(mesh_,remoteP);
        syncTools::swapBoundaryFaceList(mesh_,remoteRho);
        syncTools::swapBoundaryFaceList(mesh_,remotePsi);
        syncTools::swapBoundaryFaceList(mesh_,remoteGradP);
    }
    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch=mesh_.boundary()[patchi];
        if (isA<processorFvPatch>(patch))
        {
            const scalarField& wb=mesh_.weights().boundaryField()[patchi];
            forAll(patch,fi)
            {
                const label bi=patch.start()-mesh_.nInternalFaces()+fi;
                const label P=patch.faceCells()[fi];
                const label gN=neighbourGlobalCell(patchi,fi);
                const FaceFluxData F=evaluateCoupledFace
                (
                    mesh_.C()[P],remoteC[bi],U[P],remoteU[bi],p[P],remoteP[bi],
                    rho[P],remoteRho[bi],psi[P],remotePsi[bi],gradP[P],remoteGradP[bi],
                    wb[fi],mesh_.Sf().boundaryField()[patchi][fi],
                    nonOrthDeltaCoeffs.boundaryField()[patchi][fi],
                    nonOrthCorrectionVectors.boundaryField()[patchi][fi],
                    rhorAUf.boundaryField()[patchi][fi]
                );
                kernelPhi.boundaryFieldRef()[patchi][fi]=F.phi;
                phiConv.boundaryFieldRef()[patchi][fi]=F.phiConv;
                phiMWI.boundaryFieldRef()[patchi][fi]=F.phiMWI;
                if (legacyMomentumUpwind || deferredMomentumConvection)
                {
                    const vector advectedU =
                        F.phi >= 0 ? U[P] : remoteU[bi];
                    addMomentumFluxResponse
                    (
                        globalCell(P),
                        gN,
                        U[P],
                        remoteU[bi],
                        advectedU,
                        F,
                        false
                    );
                }
                for(direction cmpt=0;cmpt<3;++cmpt)
                {
                    check(MatSetValue(A,pr(P),dof(globalCell(P),cmpt),F.dPhi_dUP[cmpt],ADD_VALUES),"kernel processor ApU P");
                    check(MatSetValue(A,pr(P),dof(gN,cmpt),F.dPhi_dUN[cmpt],ADD_VALUES),"kernel processor ApU N");
                }
                check(MatSetValue(A,pr(P),pr(P),F.dPhi_dpP(),ADD_VALUES),"kernel processor App P");
                check(MatSetValue(A,pr(P),dof(gN,3),F.dPhi_dpN(),ADD_VALUES),"kernel processor App N");

            }
        }
        else
        {
            forAll(patch,fi)
            {
                const label P=patch.faceCells()[fi];
                const vector SfB=mesh_.Sf().boundaryField()[patchi][fi];
                const scalar rhoB=rho.boundaryField()[patchi][fi];
                const vector UB=U.boundaryField()[patchi][fi];
                const bool velocityResponds =
                    normalVelocityRespondsToCell(patchi, U);
                scalar dPhiDp = 0;
                phiConv.boundaryFieldRef()[patchi][fi]=rhoB*(UB&SfB);
                phiMWI.boundaryFieldRef()[patchi][fi]=0;
                if
                (
                    p.boundaryField()[patchi].fixesValue()
                 && velocityResponds
                )
                {
                    const scalar deltaCoeff =
                        nonOrthDeltaCoeffs.boundaryField()[patchi][fi];
                    const vector gradientDirection = mwiGradientDirection
                    (
                        SfB,
                        nonOrthCorrectionVectors.boundaryField()[patchi][fi]
                    );
                    phiMWI.boundaryFieldRef()[patchi][fi]=
                        -rhorAUf.boundaryField()[patchi][fi]*mag(SfB)
                       *
                        (
                            deltaCoeff
                           *(p.boundaryField()[patchi][fi]-p[P])
                          - (gradP[P] & gradientDirection)
                        );
                    dPhiDp =
                        rhorAUf.boundaryField()[patchi][fi]
                       *mag(SfB)*deltaCoeff;
                    check
                    (
                        MatSetValue
                        (
                            A,
                            pr(P),
                            pr(P),
                            dPhiDp,
                            ADD_VALUES
                        ),
                        "kernel boundary App"
                    );
                }
                kernelPhi.boundaryFieldRef()[patchi][fi]=
                    phiConv.boundaryField()[patchi][fi]+phiMWI.boundaryField()[patchi][fi];
                if (velocityResponds)
                    for(direction cmpt=0;cmpt<3;++cmpt)
                        check(MatSetValue(A,pr(P),dof(globalCell(P),cmpt),rhoB*SfB[cmpt],ADD_VALUES),"kernel boundary ApU");
                if
                (
                    !p.boundaryField()[patchi].fixesValue()
                 && !prescribedMassFlow_[patchi]
                )
                {
                    dPhiDp =
                        psi.boundaryField()[patchi][fi]*(UB & SfB);
                    check
                    (
                        MatSetValue
                        (
                            A,
                            pr(P),
                            pr(P),
                            dPhiDp,
                            ADD_VALUES
                        ),
                        "kernel boundary App density"
                    );
                }

                if (legacyMomentumUpwind || deferredMomentumConvection) for
                (
                    direction equationCmpt = 0;
                    equationCmpt < vector::nComponents;
                    ++equationCmpt
                )
                {
                    const PetscInt momentumRow =
                        dof(globalCell(P), equationCmpt);
                    if (velocityResponds)
                    {
                        for
                        (
                            direction variableCmpt = 0;
                            variableCmpt < vector::nComponents;
                            ++variableCmpt
                        )
                        {
                            check
                            (
                                MatSetValue
                                (
                                    A,
                                    momentumRow,
                                    dof(globalCell(P), variableCmpt),
                                    (UB[equationCmpt] - U[P][equationCmpt])
                                   *rhoB*SfB[variableCmpt],
                                    ADD_VALUES
                                ),
                                "kernel boundary momentum flux velocity response"
                            );
                        }
                    }
                    check
                    (
                        MatSetValue
                        (
                            A,
                            momentumRow,
                            pr(P),
                            (UB[equationCmpt] - U[P][equationCmpt])
                           *dPhiDp,
                            ADD_VALUES
                        ),
                        "kernel boundary momentum flux pressure response"
                    );
                }

            }
        }
    }

    // Higher-order bounded convection is used as a conservative deferred
    // correction.  The implicit matrix, the complementary delta(phi)
    // response and the MWI coefficient all use the same bounded-upwind core.
    // This retains the configured higher-order fixed point without putting
    // non-monotone limitedLinear coefficients into the coupled Jacobian.
    tmp<fv::convectionScheme<vector>> tKernelImplicitConvection;
    tmp<fv::convectionScheme<vector>> tIncomingImplicitConvection;
    if (deferredMomentumConvection)
    {
        IStringStream kernelUpwindData("bounded Gauss upwind");
        IStringStream incomingUpwindData("bounded Gauss upwind");
        tKernelImplicitConvection =
            fv::convectionScheme<vector>::New
            (
                mesh_,
                kernelPhi,
                kernelUpwindData
            );
        tIncomingImplicitConvection =
            fv::convectionScheme<vector>::New
            (
                mesh_,
                phi,
                incomingUpwindData
            );
    }
    else
    {
        ITstream& kernelSchemeData = mesh_.divScheme("div(phi,U)");
        kernelSchemeData.rewind();
        tKernelImplicitConvection =
            fv::convectionScheme<vector>::New
            (
                mesh_,
                kernelPhi,
                kernelSchemeData
            );
        kernelSchemeData.rewind();

        ITstream& incomingSchemeData = mesh_.divScheme("div(phi,U)");
        incomingSchemeData.rewind();
        tIncomingImplicitConvection =
            fv::convectionScheme<vector>::New
            (
                mesh_,
                phi,
                incomingSchemeData
            );
        incomingSchemeData.rewind();
    }

    const tmp<surfaceVectorField> tUTransportFace =
        tKernelImplicitConvection->interpolate(kernelPhi, U);
    const surfaceVectorField& UTransportFace = tUTransportFace();

    surfaceVectorField momentumDeferredFlux
    (
        IOobject
        (
            "momentumDeferredFlux",
            p.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        kernelPhi*(UTransportFace - UTransportFace)
    );

    if (deferredMomentumConvection)
    {
        ITstream& configuredSchemeData = mesh_.divScheme("div(phi,U)");
        configuredSchemeData.rewind();
        tmp<fv::convectionScheme<vector>> tConfiguredConvection =
            fv::convectionScheme<vector>::New
            (
                mesh_,
                kernelPhi,
                configuredSchemeData
            );
        configuredSchemeData.rewind();
        const tmp<surfaceVectorField> tConfiguredFace =
            tConfiguredConvection->interpolate(kernelPhi, U);
        momentumDeferredFlux =
            kernelPhi*(tConfiguredFace() - UTransportFace);

        if (highOrderTermRelaxation_ < 1.0)
        {
            surfaceVectorField& relaxedFlux =
                relaxedMomentumDeferredFlux_();
            relaxedFlux =
                (1.0 - highOrderTermRelaxation_)*relaxedFlux
              + highOrderTermRelaxation_*momentumDeferredFlux;

            if (reportHighOrderTermRelaxation_)
            {
                const scalar maxRaw =
                    max(mag(momentumDeferredFlux)).value();
                const scalar maxLag =
                    max(mag(relaxedFlux - momentumDeferredFlux)).value();
                Info<< "Momentum HOTR: max raw flux = " << maxRaw
                    << ", relative lag = "
                    << maxLag/(maxRaw + VSMALL) << endl;
            }

            momentumDeferredFlux = relaxedFlux;
        }
    }

    if (!legacyMomentumUpwind && !deferredMomentumConvection)
    {
        forAll(faceNeighbour, facei)
        {
            const label P = faceOwner[facei];
            const label N = faceNeighbour[facei];
            const FaceFluxData F = evaluateCoupledFace
            (
                mesh_.C()[P], mesh_.C()[N], U[P], U[N], p[P], p[N],
                rho[P], rho[N], psi[P], psi[N], gradP[P], gradP[N],
                faceWeights[facei], mesh_.Sf()[facei],
                nonOrthDeltaCoeffs[facei],
                nonOrthCorrectionVectors[facei], rhorAUf[facei]
            );
            addMomentumFluxResponse
            (
                globalCell(P),
                globalCell(N),
                U[P],
                U[N],
                UTransportFace[facei],
                F,
                true
            );
        }

        forAll(mesh_.boundary(), patchi)
        {
            const fvPatch& patch = mesh_.boundary()[patchi];
            if (isA<processorFvPatch>(patch))
            {
                const scalarField& wb =
                    mesh_.weights().boundaryField()[patchi];
                forAll(patch, fi)
                {
                    const label bi =
                        patch.start() - mesh_.nInternalFaces() + fi;
                    const label P = patch.faceCells()[fi];
                    const label gN = neighbourGlobalCell(patchi, fi);
                    const FaceFluxData F = evaluateCoupledFace
                    (
                        mesh_.C()[P], remoteC[bi], U[P], remoteU[bi],
                        p[P], remoteP[bi], rho[P], remoteRho[bi],
                        psi[P], remotePsi[bi], gradP[P], remoteGradP[bi],
                        wb[fi], mesh_.Sf().boundaryField()[patchi][fi],
                        nonOrthDeltaCoeffs.boundaryField()[patchi][fi],
                        nonOrthCorrectionVectors.boundaryField()[patchi][fi],
                        rhorAUf.boundaryField()[patchi][fi]
                    );
                    addMomentumFluxResponse
                    (
                        globalCell(P),
                        gN,
                        U[P],
                        remoteU[bi],
                        UTransportFace.boundaryField()[patchi][fi],
                        F,
                        false
                    );
                }
            }
            else
            {
                forAll(patch, fi)
                {
                    const label P = patch.faceCells()[fi];
                    const vector& SfB =
                        mesh_.Sf().boundaryField()[patchi][fi];
                    const scalar rhoB = rho.boundaryField()[patchi][fi];
                    const vector UB = U.boundaryField()[patchi][fi];
                    const vector& transportedU =
                        UTransportFace.boundaryField()[patchi][fi];
                    const bool velocityResponds =
                        normalVelocityRespondsToCell(patchi, U);
                    scalar dPhiDp = 0;

                    if
                    (
                        p.boundaryField()[patchi].fixesValue()
                     && velocityResponds
                    )
                    {
                        dPhiDp =
                            rhorAUf.boundaryField()[patchi][fi]
                           *mag(SfB)
                           *nonOrthDeltaCoeffs.boundaryField()[patchi][fi];
                    }
                    if
                    (
                        !p.boundaryField()[patchi].fixesValue()
                     && !prescribedMassFlow_[patchi]
                    )
                    {
                        dPhiDp =
                            psi.boundaryField()[patchi][fi]*(UB & SfB);
                    }

                    for
                    (
                        direction equationCmpt = 0;
                        equationCmpt < vector::nComponents;
                        ++equationCmpt
                    )
                    {
                        const PetscInt momentumRow =
                            dof(globalCell(P), equationCmpt);
                        const scalar transportedDifference =
                            transportedU[equationCmpt]
                          - U[P][equationCmpt];
                        if (velocityResponds)
                        {
                            for
                            (
                                direction variableCmpt = 0;
                                variableCmpt < vector::nComponents;
                                ++variableCmpt
                            )
                            {
                                check
                                (
                                    MatSetValue
                                    (
                                        A,
                                        momentumRow,
                                        dof(globalCell(P), variableCmpt),
                                        transportedDifference
                                       *rhoB*SfB[variableCmpt],
                                        ADD_VALUES
                                    ),
                                    "scheme-aware boundary momentum velocity response"
                                );
                            }
                        }
                        check
                        (
                            MatSetValue
                            (
                                A,
                                momentumRow,
                                pr(P),
                                transportedDifference*dPhiDp,
                                ADD_VALUES
                            ),
                            "scheme-aware boundary momentum pressure response"
                        );
                    }
                }
            }
        }
    }

    // UEqn was assembled by the caller before kernelPhi was reconstructed.
    // Replace its incoming-flux convection operator by the same kernel flux
    // used by the continuity residual and by the new flux-response blocks.
    tmp<fvVectorMatrix> tConvectionCorrection
    (
        tKernelImplicitConvection->fvmDiv(kernelPhi, U)
      - tIncomingImplicitConvection->fvmDiv(phi, U)
    );
    fvVectorMatrix& convectionCorrection = tConvectionCorrection.ref();
    addMomentum(A, convectionCorrection);

    addMWIPressureGradientResponse
    (
        A,
        p,
        U,
        rhorAUf,
        kernelPhi,
        UTransportFace
    );
    phi=kernelPhi;
    const tmp<volScalarField> tDivPhi=fvc::div(kernelPhi);
    const tmp<volVectorField> tMomentumDeferredCorrection =
        fvc::div(momentumDeferredFlux);

    Field<vector> momResidual
    (
        UEqn.residual()
      + convectionCorrection.residual()
      - mesh_.V()*tGradP().primitiveField()
      - mesh_.V()*tMomentumDeferredCorrection().primitiveField()
    );

    // fvMatrix::residual() adds coupled boundary sources before calling the
    // LDU residual, whose processor-interface update adds the same neighbour
    // contribution again.  Remove that extra copy so the residual matches
    // the explicitly extracted PETSc interface coefficient (-boundaryCoeff).
    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch = mesh_.boundary()[patchi];
        if (isA<processorFvPatch>(patch))
        {
            const tmp<vectorField> tNbrU =
                U.boundaryField()[patchi].patchNeighbourField();
            const vectorField& nbrU = tNbrU();
            const Field<vector>& coeffs = UEqn.boundaryCoeffs()[patchi];
            const Field<vector>& convectionCoeffs =
                convectionCorrection.boundaryCoeffs()[patchi];
            forAll(patch, facei)
            {
                momResidual[patch.faceCells()[facei]] -=
                    cmptMultiply
                    (
                        coeffs[facei] + convectionCoeffs[facei],
                        nbrU[facei]
                    );
            }
        }
    }
    // kernelPhi was reconstructed from the post-scalar EOS density.  Its
    // divergence therefore carries the scalar-induced density change as a
    // frozen nonlinear residual; psi*delta(p) supplies the density response
    // available in the present [U,p] Jacobian.
    const scalarField contResidual
    (
        -mesh_.V()*tDivPhi().primitiveField()
    );

    scalar momentumResidualNorm = 0;
    scalar continuityResidualNorm = 0;
    forAll(momResidual, celli)
    {
        momentumResidualNorm += magSqr(momResidual[celli]);
        continuityResidualNorm += sqr(contResidual[celli]);
    }
    reduce(momentumResidualNorm, sumOp<scalar>());
    reduce(continuityResidualNorm, sumOp<scalar>());
    momentumResidualNorm = sqrt(momentumResidualNorm);
    continuityResidualNorm = sqrt(continuityResidualNorm);
    const scalar etaU = previousMomentumResidual_ > 0
        ? momentumResidualNorm/(previousMomentumResidual_ + VSMALL) : 1;
    const scalar etaC = previousContinuityResidual_ > 0
        ? continuityResidualNorm/(previousContinuityResidual_ + VSMALL) : 1;
    if (Pstream::master())
    {
        Info<< "Nonlinear residuals: |RU|=" << momentumResidualNorm
            << ", |Rc|=" << continuityResidualNorm
            << ", etaU=" << etaU << ", etaC=" << etaC << endl;
    }
    previousMomentumResidual_ = momentumResidualNorm;
    previousContinuityResidual_ = continuityResidualNorm;

    forAll(momResidual, celli)
    {
        check(VecSetValue(b, ux(celli), momResidual[celli].x(), INSERT_VALUES), "rhs Ux");
        check(VecSetValue(b, uy(celli), momResidual[celli].y(), INSERT_VALUES), "rhs Uy");
        check(VecSetValue(b, uz(celli), momResidual[celli].z(), INSERT_VALUES), "rhs Uz");
        check(VecSetValue(b, pr(celli), contResidual[celli], INSERT_VALUES), "rhs p");
    }

    check(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY), "MatAssemblyBegin");
    check(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY), "MatAssemblyEnd");
    check(VecAssemblyBegin(b), "VecAssemblyBegin");
    check(VecAssemblyEnd(b), "VecAssemblyEnd");

    if (verifyJacobian_ && !jacobianVerified_)
    {
        const surfaceScalarField rhoF("rhoF", fvc::interpolate(rho));
        verifyContinuityJacobian(A, U, p, rho, psi, rhoF, rhorAUf);
        verifyMomentumJacobian
        (
            A,
            UEqn,
            U,
            p,
            rho,
            psi,
            rhoF,
            rhorAUf,
            kernelPhi,
            UTransportFace,
            convectionCorrection
        );
        if (verifyLinearPressureMWI_)
        {
            verifyLinearPressureMWI(rhorAUf);
        }
        jacobianVerified_ = true;
    }

    // In an explicitly selected, independently pressure-anchored compressible
    // formulation, retain every continuity row: deleting one would turn its
    // initial pressure into an isolated internal pressure constraint.  The
    // caller is responsible for ensuring that the complete all-Neumann system
    // actually contains independent absolute-pressure information.
    //
    // A reference cell is optional for cases that require a pressure datum.
    if (p.needReference() && !solveAbsolutePressure_)
    {
        label globalRefCell = -1;
        if (refCell >= 0 && refCell < mesh_.nCells())
        {
            globalRefCell = globalCell(refCell);
        }
        reduce(globalRefCell, maxOp<label>());
        if (globalRefCell < 0)
        {
            FatalErrorInFunction
                << "No processor owns the pressure reference cell"
                << exit(FatalError);
        }

        const PetscInt pRef = dof(globalRefCell, 3);
        const PetscInt nRef =
            (pRef >= rowStart && pRef < rowEnd) ? 1 : 0;
        check
        (
            MatZeroRowsColumns(A, nRef, &pRef, 1.0, nullptr, b),
            "pressure reference"
        );
    }

    check(KSPSetOperators(ksp, A, A), "KSPSetOperators");
    if (!coupledPatternLocked_)
    {
        check
        (
            MatSetOption(A, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_TRUE),
            "lock cached coupled matrix pattern"
        );
        coupledPatternLocked_ = true;
    }
    check(KSPSolve(ksp, b, dx), "KSPSolve");

    KSPConvergedReason reason;
    PetscInt iterations;
    PetscReal residualNorm;
    check(KSPGetConvergedReason(ksp, &reason), "KSPGetConvergedReason");
    check(KSPGetIterationNumber(ksp, &iterations), "KSPGetIterationNumber");
    check(KSPGetResidualNorm(ksp, &residualNorm), "KSPGetResidualNorm");
    if (reason < 0)
    {
        FatalErrorInFunction
            << "PETSc U-p solve diverged, reason " << reason
            << exit(FatalError);
    }

    const PetscScalar* values = nullptr;
    check(VecGetArrayRead(dx, &values), "VecGetArrayRead");

    vectorField deltaU(n, vector::zero);
    scalarField deltaP(n, 0.0);
    scalar maxDeltaUMag = 0.0;
    scalar maxDeltaPAbs = 0.0;
    scalar maxRelativeDeltaU = 0.0;
    scalar maxRelativeDeltaP = 0.0;
    forAll(deltaP, celli)
    {
        const label localBase = 4*celli;
        deltaU[celli] = vector
        (
            values[localBase],
            values[localBase + 1],
            values[localBase + 2]
        );
        deltaP[celli] = values[localBase + 3];
        maxDeltaUMag = max(maxDeltaUMag, mag(deltaU[celli]));
        maxDeltaPAbs = max(maxDeltaPAbs, mag(deltaP[celli]));
        maxRelativeDeltaU = max
        (
            maxRelativeDeltaU,
            mag(deltaU[celli])/(mag(U[celli]) + scalar(1.0))
        );
        maxRelativeDeltaP = max
        (
            maxRelativeDeltaP,
            mag(deltaP[celli])/(mag(p[celli]) + scalar(1.0))
        );
    }
    check(VecRestoreArrayRead(dx, &values), "VecRestoreArrayRead");
    reduce(maxDeltaUMag, maxOp<scalar>());
    reduce(maxDeltaPAbs, maxOp<scalar>());
    reduce(maxRelativeDeltaU, maxOp<scalar>());
    reduce(maxRelativeDeltaP, maxOp<scalar>());

    // Globalise the Newton correction before changing the state.  A
    // fraction-to-the-boundary pressure limit preserves the thermodynamic
    // domain, while the velocity trust region controls sonic-point steps.
    scalar stepScale = damping_;

    forAll(deltaP, celli)
    {
        if (p[celli] <= 0 || rho[celli] <= 0)
        {
            FatalErrorInFunction
                << "Non-positive input state before U-p correction at cell "
                << celli << exit(FatalError);
        }

        if (deltaP[celli] < 0)
        {
            stepScale = min
            (
                stepScale,
                (1.0-pressureStepFloorFraction_)
               *p[celli]/(-deltaP[celli])
            );
        }

        // For a non-ideal equation of state, psi can vary sharply near the
        // critical region.  Apply the same fraction-to-boundary protection
        // to the linearized density update rho + psi*deltaP.
        const scalar deltaRho = psi[celli]*deltaP[celli];
        if (deltaRho < 0)
        {
            stepScale = min
            (
                stepScale,
                (1.0-pressureStepFloorFraction_)*rho[celli]/(-deltaRho)
            );
        }

        const scalar thermodynamicSpeed =
            sqrt(max(p[celli]/rho[celli], VSMALL));
        stepScale = min
        (
            stepScale,
            velocityStepThermoRatio_*thermodynamicSpeed
           /(mag(deltaU[celli]) + VSMALL)
        );
    }
    reduce(stepScale, minOp<scalar>());

    if (stepScale <= VSMALL)
    {
        FatalErrorInFunction
            << "No admissible positive-state U-p Newton step"
            << exit(FatalError);
    }

    forAll(deltaP, celli)
    {
        U[celli] += stepScale*deltaU[celli];
        p[celli] += stepScale*deltaP[celli];
    }

    Info<< "Raw U-p correction: max |deltaU|=" << maxDeltaUMag
        << ", max |deltaP|=" << maxDeltaPAbs
        << ", max |deltaU|/(|U|+1)=" << maxRelativeDeltaU
        << ", max |deltaP|/(|p|+1)=" << maxRelativeDeltaP
        << endl;

    Info<< "PETSc U-p correction: iterations=" << iterations
        << ", residual=" << residualNorm
        << ", configured damping=" << damping_
        << ", accepted step=" << stepScale << endl;
}


void petscUPCoupledSolver::acceptDensityAndReconstructFlux
(
    volVectorField& U,
    const volScalarField& p,
    const volScalarField& pBeforeCorrection,
    const volScalarField& rhoBeforeCorrection,
    volScalarField& rho,
    const volScalarField& psi,
    surfaceScalarField& phi,
    const volScalarField& rAU
) const
{
    // Accept the frozen-(T,Y) pressure response using the pressure that remains
    // after boundary correction and pressure limiting.  This keeps the state
    // consistent even when the caller changes the raw PETSc pressure update.
    forAll(rho, celli)
    {
        rho[celli] =
            rhoBeforeCorrection[celli]
          + psi[celli]*(p[celli] - pBeforeCorrection[celli]);
    }

    // calculated density patches do not update themselves.  Apply the same
    // accepted pressure response explicitly on physical patches, then let
    // OpenFOAM update constraint and processor patches.
    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch = mesh_.boundary()[patchi];
        if (!isA<processorFvPatch>(patch))
        {
            forAll(patch, facei)
            {
                rho.boundaryFieldRef()[patchi][facei] =
                    rhoBeforeCorrection.boundaryField()[patchi][facei]
                  + psi.boundaryField()[patchi][facei]
                   *(
                        p.boundaryField()[patchi][facei]
                      - pBeforeCorrection.boundaryField()[patchi][facei]
                    );
            }
        }
    }
    rho.correctBoundaryConditions();
    // flowRateInletVelocity uses the registered rho patch to enforce its
    // prescribed mass flow.  Refresh it after accepting the pressure-density
    // correction and before reconstructing the production mass flux.
    U.correctBoundaryConditions();

    surfaceScalarField phiConv
    (
        IOobject
        (
            "phiConv",
            p.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_,
        dimensionedScalar("zero", phi.dimensions(), 0)
    );
    surfaceScalarField phiMWI
    (
        IOobject
        (
            "phiMWI",
            p.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_,
        dimensionedScalar("zero", phi.dimensions(), 0)
    );

    const volVectorField acceptedGradP
    (
        IOobject
        (
            "acceptedGradP",
            p.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        fvc::grad(p)
    );
    const surfaceScalarField acceptedRhorAUf
    (
        IOobject
        (
            "acceptedRhorAUf",
            p.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        fvc::interpolate(rho*rAU)
    );
    const surfaceScalarField& nonOrthDeltaCoeffs =
        mesh_.nonOrthDeltaCoeffs();
    const surfaceVectorField& nonOrthCorrectionVectors =
        mesh_.nonOrthCorrectionVectors();

    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();
    const scalarField& weights = mesh_.weights().primitiveField();
    forAll(neighbour, facei)
    {
        const label P = owner[facei];
        const label N = neighbour[facei];
        const FaceFluxData F = evaluateCoupledFace
        (
            mesh_.C()[P],
            mesh_.C()[N],
            U[P],
            U[N],
            p[P],
            p[N],
            rho[P],
            rho[N],
            psi[P],
            psi[N],
            acceptedGradP[P],
            acceptedGradP[N],
            weights[facei],
            mesh_.Sf()[facei],
            nonOrthDeltaCoeffs[facei],
            nonOrthCorrectionVectors[facei],
            acceptedRhorAUf[facei]
        );
        phi[facei] = F.phi;
        phiConv[facei] = F.phiConv;
        phiMWI[facei] = F.phiMWI;
    }

    vectorField remoteC
    (
        mesh_.nFaces() - mesh_.nInternalFaces(),
        vector::zero
    );
    vectorField remoteU(remoteC.size(), vector::zero);
    vectorField remoteGradP(remoteC.size(), vector::zero);
    scalarField remoteP(remoteC.size(), 0.0);
    scalarField remoteRho(remoteC.size(), 0.0);
    scalarField remotePsi(remoteC.size(), 0.0);
    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch = mesh_.boundary()[patchi];
        if (!isA<processorFvPatch>(patch))
        {
            continue;
        }

        forAll(patch, facei)
        {
            const label bFacei =
                patch.start() - mesh_.nInternalFaces() + facei;
            const label P = patch.faceCells()[facei];
            remoteC[bFacei] = mesh_.C()[P];
            remoteU[bFacei] = U[P];
            remoteP[bFacei] = p[P];
            remoteRho[bFacei] = rho[P];
            remotePsi[bFacei] = psi[P];
            remoteGradP[bFacei] = acceptedGradP[P];
        }
    }
    if (Pstream::parRun())
    {
        syncTools::swapBoundaryFaceList(mesh_, remoteC);
        syncTools::swapBoundaryFaceList(mesh_, remoteU);
        syncTools::swapBoundaryFaceList(mesh_, remoteP);
        syncTools::swapBoundaryFaceList(mesh_, remoteRho);
        syncTools::swapBoundaryFaceList(mesh_, remotePsi);
        syncTools::swapBoundaryFaceList(mesh_, remoteGradP);
    }

    forAll(mesh_.boundary(), patchi)
    {
        const fvPatch& patch = mesh_.boundary()[patchi];
        if (isA<processorFvPatch>(patch))
        {
            const scalarField& patchWeights =
                mesh_.weights().boundaryField()[patchi];
            forAll(patch, facei)
            {
                const label bFacei =
                    patch.start() - mesh_.nInternalFaces() + facei;
                const label P = patch.faceCells()[facei];
                const FaceFluxData F = evaluateCoupledFace
                (
                    mesh_.C()[P],
                    remoteC[bFacei],
                    U[P],
                    remoteU[bFacei],
                    p[P],
                    remoteP[bFacei],
                    rho[P],
                    remoteRho[bFacei],
                    psi[P],
                    remotePsi[bFacei],
                    acceptedGradP[P],
                    remoteGradP[bFacei],
                    patchWeights[facei],
                    mesh_.Sf().boundaryField()[patchi][facei],
                    nonOrthDeltaCoeffs.boundaryField()[patchi][facei],
                    nonOrthCorrectionVectors.boundaryField()[patchi][facei],
                    acceptedRhorAUf.boundaryField()[patchi][facei]
                );
                phi.boundaryFieldRef()[patchi][facei] = F.phi;
                phiConv.boundaryFieldRef()[patchi][facei] = F.phiConv;
                phiMWI.boundaryFieldRef()[patchi][facei] = F.phiMWI;
            }
        }
        else
        {
            forAll(patch, facei)
            {
                const label P = patch.faceCells()[facei];
                const vector Sf =
                    mesh_.Sf().boundaryField()[patchi][facei];
                const scalar rhoB =
                    rho.boundaryField()[patchi][facei];
                const vector UB = U.boundaryField()[patchi][facei];
                phiConv.boundaryFieldRef()[patchi][facei] = rhoB*(UB & Sf);
                phiMWI.boundaryFieldRef()[patchi][facei] = 0.0;

                if
                (
                    p.boundaryField()[patchi].fixesValue()
                 && normalVelocityRespondsToCell(patchi, U)
                )
                {
                    const scalar deltaCoeff =
                        nonOrthDeltaCoeffs.boundaryField()[patchi][facei];
                    const vector gradientDirection = mwiGradientDirection
                    (
                        Sf,
                        nonOrthCorrectionVectors.boundaryField()[patchi][facei]
                    );
                    phiMWI.boundaryFieldRef()[patchi][facei] =
                        -acceptedRhorAUf.boundaryField()[patchi][facei]
                        *mag(Sf)
                        *
                        (
                            deltaCoeff
                           *(
                                p.boundaryField()[patchi][facei] - p[P]
                            )
                          - (acceptedGradP[P] & gradientDirection)
                        );
                }
                phi.boundaryFieldRef()[patchi][facei] =
                    phiConv.boundaryField()[patchi][facei]
                  + phiMWI.boundaryField()[patchi][facei];
            }
        }
    }

    if (p.time().outputTime())
    {
        phiConv.write();
        phiMWI.write();
    }
}


} // End namespace Foam
