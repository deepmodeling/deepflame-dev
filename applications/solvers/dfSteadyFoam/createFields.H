Info<< "Reading thermophysical properties\n" << endl;

CanteraMixture::setEnergyName(useCoupled ? "ha" : "hs");

auto readVelocity = [&]()
{
    Info<< "Reading field U\n" << endl;
    return new volVectorField
    (
        IOobject("U", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
        mesh
    );
};

autoPtr<volVectorField> velocity;
autoPtr<surfaceScalarField> massFlux;
bool preserveRestartPhi = false;
if (useCoupled)
{
    // totalPressure and totalTemperature may look up U and phi during
    // construction of the thermodynamic fields.
    velocity.reset(readVelocity());
    IOobject header
    (
        "phi", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT,
        IOobject::NO_WRITE, false
    );
    preserveRestartPhi =
        simple.dict().lookupOrDefault<Switch>("preserveRestartFlux", false)
     && header.typeHeaderOk<surfaceScalarField>(true);
    massFlux.reset(new surfaceScalarField
    (
        IOobject("phi", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
        dimensionedScalar("rhoRef", dimDensity, 1.0)
       *(linearInterpolate(velocity()) & mesh.Sf())
    ));
}

const word combModelName
(
    IOdictionary
    (
        IOobject
        (
            "combustionProperties",
            runTime.constant(),
            mesh,
            IOobject::MUST_READ,
            IOobject::NO_WRITE,
            false
        )
    ).lookup("combustionModel")
);

const bool useSingleStepMixture = useCoupled &&
(
    combModelName == "eddyDissipationModel"
 || combModelName == "infinitelyFastChemistry"
);

fluidThermo* pThermo = nullptr;

if (useSingleStepMixture)
{
    Info<< "Selecting single-step Cantera mixture for "
        << combModelName << endl;

    pThermo = new heRhoThermo<rhoThermo, dfSingleStepReactingMixture>
    (
        mesh,
        word::null
    );
}
else
{
    pThermo = new heRhoThermo<rhoThermo, CanteraMixture>
    (
        mesh,
        word::null
    );
}

fluidThermo& thermo = *pThermo;
const volScalarField& psi = thermo.psi();
volScalarField& p = thermo.p();
volScalarField& T = thermo.T();
T.correctBoundaryConditions();
volScalarField rho
(
    IOobject
    (
        "rho",
        runTime.timeName(),
        mesh,
        IOobject::READ_IF_PRESENT,
        IOobject::AUTO_WRITE
    ),
    thermo.rho()
);

if (!useCoupled)
{
    velocity.reset(readVelocity());
    massFlux.reset(new surfaceScalarField
    (
        IOobject("phi", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
        linearInterpolate(rho*velocity()) & mesh.Sf()
    ));
}

volVectorField& U = velocity();
surfaceScalarField& phi = massFlux();
if (useCoupled)
{
    if (preserveRestartPhi)
    {
        Info<< "Preserving checkpoint mass flux, including pressure-interpolation correction"
            << endl;
    }
    else
    {
        phi = linearInterpolate(rho*U) & mesh.Sf();
    }
}
U.correctBoundaryConditions();
p.correctBoundaryConditions();

const bool solveAbsolutePressure =
    useCoupled && simple.dict().lookupOrDefault<Switch>("solveAbsolutePressure", true);
pressureControl pressureControl
(
    p, rho, simple.dict(), useCoupled && !solveAbsolutePressure
);
if (useCoupled)
{
    Info<< "Absolute compressible pressure solve: "
        << (solveAbsolutePressure ? "on" : "off") << endl;
}

mesh.setFluxRequired(p.name());

Info<< "Creating turbulence model\n" << endl;
autoPtr<compressible::turbulenceModel> turbulence
(
    compressible::turbulenceModel::New
    (
        rho,
        U,
        phi,
        thermo
    )
);

Info<< "Creating reaction model\n" << endl;
autoPtr<CombustionModel<basicThermo>> combustion
(
    CombustionModel<basicThermo>::New(thermo, turbulence())
);
Info<< "end Creating reaction model\n" << endl;

Info << "Combustion Model Name is confirmed as "<< combModelName << endl;

const word turbName(mesh.objectRegistry::lookupObject<IOdictionary>("turbulenceProperties").lookup("simulationType"));

dfChemistryModel<basicThermo>* chemistry = combustion->chemistry();
PtrList<volScalarField>& Y = chemistry->Y();
forAll(Y, i)
{
    Y[i].correctBoundaryConditions();
}
const word inertSpecie(chemistry->lookup("inertSpecie"));
const label inertIndex(chemistry->species()[inertSpecie]);
chemistry->updateEnergy();

if(combModelName!="ESF" && combModelName!="flareFGM"  && combModelName!="DeePFGM" && combModelName!="FSD")
{
    chemistry->correctThermo();
    Info<< "At initial time, min/max(T) = " << min(T).value() << ", " << max(T).value() << endl;
}
rho = thermo.rho();

//for dpdt

Info<< "Creating field kinetic energy K\n" << endl;
volScalarField K("K", 0.5*magSqr(U));

multivariateSurfaceInterpolationScheme<scalar>::fieldTable fields;

dimensionedScalar initialMass = fvc::domainIntegrate(rho);

#include "createMRF.H"
#include "createFvOptions.H"

if(combModelName!="ESF" && combModelName!="flareFGM"  && combModelName!="DeePFGM" && combModelName!="FSD")
{
forAll(Y, i)
{
    fields.add(Y[i]);
}
fields.add(thermo.he());
}

const scalar Sct = chemistry->lookupOrDefault("Sct", 1.);

IOdictionary CanteraTorchProperties
(
    IOobject
    (
        "CanteraTorchProperties",
        runTime.constant(),
        mesh,
        IOobject::MUST_READ,
        IOobject::NO_WRITE
    )
);

volScalarField UEqn_A
(
    IOobject
    (
        "A("+U.name()+')',
        runTime.timeName(),
        mesh,
        IOobject::NO_READ,
        IOobject::NO_WRITE
    ),
    mesh,
    dimensionedScalar(dimensionSet(1,-3,-1,0,0,0,0), Zero),
    extrapolatedCalculatedFvPatchScalarField::typeName
);

const Switch splitting = CanteraTorchProperties.lookupOrDefault("splittingStrategy", false);
#ifdef USE_PYTORCH
    const Switch log_ = CanteraTorchProperties.subDict("TorchSettings").lookupOrDefault("log", false);
    const Switch torch_ = CanteraTorchProperties.subDict("TorchSettings").lookupOrDefault("torch", false);
#endif
#ifdef USE_LIBTORCH
    const Switch log_ = CanteraTorchProperties.subDict("TorchSettings").lookupOrDefault("log", false);
    const Switch torch_ = CanteraTorchProperties.subDict("TorchSettings").lookupOrDefault("torch", false);
#endif
