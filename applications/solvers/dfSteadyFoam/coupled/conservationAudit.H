#ifndef conservationAudit_H
#define conservationAudit_H
#include "CanteraMixture.H"
#include "fvCFD.H"
#include "convectionScheme.H"
#include "multivariateSurfaceInterpolationScheme.H"
namespace Foam
{
extern bool conservationAuditEnabled;
class conservationAudit
{
    const fvMesh& mesh_;
    wordList elements_;
    List<scalarField> weights_, inputY_, rawY_;
    scalarField rawH_;
    PtrList<fvScalarMatrix> speciesMatrices_;
    autoPtr<fvScalarMatrix> energyMatrix_;
public:
    conservationAudit(const fvMesh& mesh, const CanteraMixture& mixture,
                      const PtrList<volScalarField>& Y)
    : mesh_(mesh), speciesMatrices_(Y.size())
    {
        const auto gas=const_cast<CanteraMixture&>(mixture).CanteraGas();
        elements_.setSize(gas->nElements());
        weights_.setSize(gas->nElements());
        forAll(elements_,e)
        {
            elements_[e]=gas->elementName(e);
            weights_[e].setSize(Y.size());
            forAll(Y,i)
            {
                const auto s=gas->speciesIndex(Y[i].name());
                weights_[e][i]=gas->nAtoms(s,e)*gas->atomicWeight(e)/gas->molecularWeight(s);
            }
        }
    }
    void begin(const PtrList<volScalarField>& Y)
    {
        if (!conservationAuditEnabled) return;
        inputY_.setSize(Y.size());
        forAll(Y,i) inputY_[i]=Y[i].primitiveField();
        speciesMatrices_.clear(); speciesMatrices_.setSize(Y.size());
        energyMatrix_.clear();
    }
    void raw(const PtrList<volScalarField>& Y, const volScalarField& h)
    {
        if (!conservationAuditEnabled) return;
        rawY_.setSize(Y.size());
        forAll(Y,i) rawY_[i]=Y[i].primitiveField();
        rawH_=h.primitiveField();
    }
    void captureSpecies(label i,const fvScalarMatrix& eq)
    {
        if (!conservationAuditEnabled) return;
        speciesMatrices_.set(i,new fvScalarMatrix(eq));
        if (eq.psi().name() == "CH4")
        {
            const scalarField aV
            (
                mesh_.V()
               *mesh_.lookupObject<volScalarField>("EDC_kappa").primitiveField()
               *mesh_.lookupObject<volScalarField>("rho").primitiveField()
               /max(mesh_.lookupObject<volScalarField>("tauStar").primitiveField(), scalar(1e-15))
            );
            const scalarField transportDiag(eq.diag()-aV);
            Info<< "AuditStiffness aVsum=" << gSum(aV)
                << " transportDiagSum=" << gSum(transportDiag)
                << " maxChemistryToTransport="
                << gMax(aV/max(mag(transportDiag),scalar(VSMALL)))
                << endl;
        }
    }
    void captureEnergy(const fvScalarMatrix& eq)
    { if (conservationAuditEnabled) energyMatrix_.reset(new fvScalarMatrix(eq)); }

    // Match fvScalarMatrix::solveSegregated: add boundary diagonals and
    // physical boundary sources once, then let ldu handle coupled neighbours.
    tmp<scalarField> frozenResidual(fvScalarMatrix& eq) const
    {
        lduMatrix matrix(eq);
        scalarField source(eq.source());
        forAll(eq.psi().boundaryField(),p)
        {
            const labelUList& addr=eq.lduAddr().patchAddr(p);
            forAll(addr,f)
            {
                matrix.diag()[addr[f]]+=eq.internalCoeffs()[p][f];
                if (!eq.psi().boundaryField()[p].coupled())
                    source[addr[f]]+=eq.boundaryCoeffs()[p][f];
            }
        }
        return matrix.residual(eq.psi().primitiveField(),source,eq.boundaryCoeffs(),
            eq.psi().boundaryField().scalarInterfaces(),0);
    }
    template<class Chemistry>
    void report(const word& stage,const PtrList<volScalarField>& Y,
        const volScalarField& h,const volScalarField& rho,
        const surfaceScalarField& phi,const volScalarField& D,const Chemistry& chemistry)
    {
        if (!conservationAuditEnabled) return;
        const scalarField& V=mesh_.V();
        scalarField sumY(mesh_.nCells(),0);
        scalar ymin=GREAT;
        forAll(Y,i) { sumY+=Y[i].primitiveField(); ymin=min(ymin,gMin(Y[i].primitiveField())); }
        Info<< "AuditState stage=" << stage << " sumYMaxError=" << gMax(mag(sumY-1))
            << " minY=" << ymin << " deltaHMax=" << gMax(mag(h.primitiveField()-rawH_))
            << " deltaHInventory=" << gSum(V*rho.primitiveField()*(h.primitiveField()-rawH_)) << endl;
        if (energyMatrix_.valid())
        {
            const scalarField r(frozenResidual(energyMatrix_()));
            Info<< "AuditFrozenEnergy stage=" << stage << " L1=" << gSum(mag(r))
                << " net=" << gSum(r) << endl;
        }
        forAll(Y,i)
        {
            if (speciesMatrices_.set(i))
            {
                const scalarField r(frozenResidual(speciesMatrices_[i]));
                Info<< "AuditFrozenSpecies stage=" << stage << " species=" << Y[i].name()
                    << " L1=" << gSum(mag(r)) << " net=" << gSum(r) << endl;
            }
        }
        const volScalarField divPhi(fvc::div(phi));
        const volScalarField& kappa=mesh_.lookupObject<volScalarField>("EDC_kappa");
        const volScalarField& tau=mesh_.lookupObject<volScalarField>("tauStar");
        const scalarField a(kappa.primitiveField()*rho.primitiveField()/max(tau.primitiveField(),scalar(1e-15)));
        // Evaluate the target spatial flux at the reported state.  A
        // multivariateSelection scheme requires the full species/he field
        // table; the single-field fvc::flux factory cannot construct it.
        // Keep the original first-order diagnostic path exactly unchanged.
        ITstream& schemeData = mesh_.divScheme("div(phi,Yi_h)");
        const bool legacyUpwind =
            schemeData.size() == 3
         && schemeData[0].isWord() && schemeData[0].wordToken() == "bounded"
         && schemeData[1].isWord() && schemeData[1].wordToken() == "Gauss"
         && schemeData[2].isWord() && schemeData[2].wordToken() == "upwind";
        multivariateSurfaceInterpolationScheme<scalar>::fieldTable auditFields;
        tmp<fv::convectionScheme<scalar>> auditConvection;
        if (!legacyUpwind)
        {
            forAll(Y,i) auditFields.add(Y[i]);
            auditFields.add(h);
            schemeData.rewind();
            if (schemeData.size() && schemeData[0].isWord()
                && schemeData[0].wordToken() == "bounded")
                schemeData.tokenIndex() = 1;
            auditConvection = fv::convectionScheme<scalar>::New
                (mesh_, auditFields, phi, schemeData);
            schemeData.rewind();
            Info<< "AuditFlux stage=" << stage
                << " convection=instantaneous-shared-multivariate"
                << " HOTR=unfiltered-target-flux"
                << " frozenEquationResidual=reported-separately" << endl;
        }
        // The frozen matrix residual above includes the actual deferred/HOTR
        // source used by the equation.  Do not mislabel the instantaneous
        // target flux below as that iteration's relaxed equation flux.
        PtrList<surfaceScalarField> convSpecies(Y.size()), diffSpecies(Y.size());
        forAll(Y,i)
        {
            if (legacyUpwind)
                convSpecies.set(i,new surfaceScalarField(fvc::flux(phi,Y[i],"div(phi,Yi_h)")));
            else
                convSpecies.set(i,new surfaceScalarField
                    (phi*auditConvection->interpolate(phi,Y[i])));
            diffSpecies.set(i,new surfaceScalarField(-fvc::interpolate(D)*fvc::snGrad(Y[i])*mesh_.magSf()));
        }
        forAll(phi.boundaryField(),p)
        {
            if (mesh_.boundary()[p].coupled()) continue;
            scalar incoming=-sum(min(phi.boundaryField()[p],scalar(0)));
            scalar outgoing=sum(max(phi.boundaryField()[p],scalar(0)));
            reduce(incoming,sumOp<scalar>()); reduce(outgoing,sumOp<scalar>());
            if (incoming || outgoing)
                Info<< "AuditBoundary stage=" << stage << " patch=" << mesh_.boundary()[p].name()
                    << " incoming=" << incoming << " outgoing=" << outgoing << endl;
        }
        forAll(elements_,e)
        {
            volScalarField z(IOobject("auditZ",mesh_.time().timeName(),mesh_,
                IOobject::NO_READ,IOobject::NO_WRITE,false),0.0*Y[0]);
            scalarField zi(mesh_.nCells(),0),zr(zi),source(zi);
            forAll(Y,i)
            {
                z+=weights_[e][i]*Y[i];
                zi+=weights_[e][i]*inputY_[i];
                zr+=weights_[e][i]*rawY_[i];
                source+=weights_[e][i]*chemistry.RR(i).field();
            }
            source*=kappa.primitiveField();
            surfaceScalarField conv(IOobject("auditConv",mesh_.time().timeName(),mesh_,
                IOobject::NO_READ,IOobject::NO_WRITE,false),0.0*convSpecies[0]);
            surfaceScalarField diff(IOobject("auditDiff",mesh_.time().timeName(),mesh_,
                IOobject::NO_READ,IOobject::NO_WRITE,false),0.0*diffSpecies[0]);
            forAll(Y,i) { conv+=weights_[e][i]*convSpecies[i]; diff+=weights_[e][i]*diffSpecies[i]; }
            const surfaceScalarField flux(conv+diff);
            const volScalarField divFlux(fvc::div(flux));
            const scalarField physical(divFlux.primitiveField()-source);
            const scalarField boundedTerm(divPhi.primitiveField()*z.primitiveField());
            const scalarField lag(a*(z.primitiveField()-zi));
            scalar net=0,inward=0,outward=0,diffNet=0;
            forAll(phi.boundaryField(),p)
            {
                if (mesh_.boundary()[p].coupled()) continue;
                const scalarField& f=flux.boundaryField()[p];
                net+=sum(f); inward-=sum(min(f,scalar(0))); outward+=sum(max(f,scalar(0)));
                diffNet+=sum(diff.boundaryField()[p]);
            }
            reduce(net,sumOp<scalar>()); reduce(inward,sumOp<scalar>());
            reduce(outward,sumOp<scalar>()); reduce(diffNet,sumOp<scalar>());
            Info<< "AuditElement stage=" << stage << " element=" << elements_[e]
                << " sourceL1=" << gSum(V*mag(source))
                << " sourceNet=" << gSum(V*source)
                << " physicalL1=" << gSum(V*mag(physical))
                << " boundedTermNet=" << gSum(V*boundedTerm)
                << " lagSourceNet=" << gSum(V*lag)
                << " boundedTermL1=" << gSum(V*mag(boundedTerm))
                << " boundedL1=" << gSum(V*mag(physical-boundedTerm))
                << " lagSourceL1=" << gSum(V*mag(lag))
                << " boundedLagL1=" << gSum(V*mag(physical-boundedTerm+lag))
                << " netFlux=" << net << " inlet=" << inward << " outlet=" << outward
                << " diffusionNet=" << diffNet
                << " deltaZMax=" << gMax(mag(z.primitiveField()-zr))
                << " inventory=" << gSum(V*rho.primitiveField()*z.primitiveField())
                << " deltaInventory=" << gSum(V*rho.primitiveField()*(z.primitiveField()-zr))
                << endl;
        }
    }
};
}
#endif

