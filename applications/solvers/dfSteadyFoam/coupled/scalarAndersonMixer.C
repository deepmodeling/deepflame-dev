#include "conservationAudit.H"
#include "scalarAndersonMixer.H"
#include "elementConservativeProjection.H"
#include "aaSpeciesAdmissibility.H"

namespace Foam
{

scalarAndersonMixer::scalarAndersonMixer
(
    const fvMesh& mesh,
    const dictionary& controls,
    const bool solveAbsolutePressure
)
:
    mesh_(mesh),
    enabled_
    (
        controls.lookupOrDefault<bool>("scalarAnderson", false)
    ),
    speciesMetric_(controls.lookupOrDefault<bool>("scalarAndersonSpeciesMetric",false)),
    speciesMetricFloor_(max(controls.lookupOrDefault<scalar>("scalarAndersonSpeciesMetricFloor",1e-8),scalar(VSMALL))),
    enthalpyScale_(controls.lookupOrDefault<scalar>("scalarAndersonEnthalpyScale", 1e6)),
    preserveElements_(controls.lookupOrDefault<bool>("scalarAndersonPreserveElements", false)),
    weightedElementProjection_(controls.lookupOrDefault<bool>("scalarAndersonWeightedElementProjection",false)),
    coupledFlow_(controls.lookupOrDefault<bool>("scalarAndersonCoupledFlow", false)),
    conservationMetric_(controls.lookupOrDefault<bool>("scalarAndersonConservationMetric",false)),
    velocityScale_(controls.lookupOrDefault<scalar>("scalarAndersonVelocityScale",1000)),
    pressureScale_(controls.lookupOrDefault<scalar>("scalarAndersonPressureScale",1e6)),
    startIteration_
    (
        controls.lookupOrDefault<scalar>("scalarAndersonStartIteration", 0)
    ),
    depth_
    (
        controls.lookupOrDefault<label>("scalarAndersonDepth", 3)
    ),
    regularisation_
    (
        controls.lookupOrDefault<scalar>
        (
            "scalarAndersonRegularisation",
            1e-8
        )
    ),
    maxCoefficientNorm_
    (
        controls.lookupOrDefault<scalar>
        (
            "scalarAndersonMaxCoefficientNorm",
            10.0
        )
    ),
    maxHistoryLengthRatio_
    (
        controls.lookupOrDefault<scalar>
        (
            "scalarAndersonMaxHistoryLengthRatio",
            1e3
        )
    ),
    minHistoryAngle_
    (
        controls.lookupOrDefault<scalar>
        (
            "scalarAndersonMinHistoryAngle",
            0.1
        )
    ),
    maxPredictedGain_
    (
        controls.lookupOrDefault<scalar>
        (
            "scalarAndersonMaxPredictedGain",
            0.999
        )
    ),
    maxStepRatio_
    (
        controls.lookupOrDefault<scalar>
        (
            "scalarAndersonMaxStepRatio",
            1.0
        )
    ),
    restartResidualGrowth_
    (
        controls.lookupOrDefault<scalar>
        (
            "scalarAndersonRestartResidualGrowth",
            1.25
        )
    ),
    input_(),
    previousResidual_(),
    previousOutput_(),
    deltaResidualHistory_(),
    deltaOutputHistory_(),
    inputStored_(false),
    previousStored_(false),
    previousRawResidualNorm_(GREAT)
{
    if (coupledFlow_ && !solveAbsolutePressure)
    {
        FatalIOErrorInFunction(controls)
            << "Experimental coupled AA currently requires solveAbsolutePressure"
            << exit(FatalIOError);
    }
    if (!std::isfinite(velocityScale_) || velocityScale_<=0
     || !std::isfinite(pressureScale_) || pressureScale_<=0)
    {
        FatalIOErrorInFunction(controls) << "AA flow scales must be positive"
            << exit(FatalIOError);
    }
    if (!std::isfinite(enthalpyScale_) || enthalpyScale_ <= 0)
    {
        FatalIOErrorInFunction(controls)
            << "scalarAndersonEnthalpyScale must be finite and positive"
            << exit(FatalIOError);
    }
    if (depth_ < 1)
    {
        FatalIOErrorInFunction(controls)
            << "scalarAndersonDepth must be at least one"
            << exit(FatalIOError);
    }
    if (startIteration_ < 0)
    {
        FatalIOErrorInFunction(controls)
            << "scalarAndersonStartIteration must be non-negative"
            << exit(FatalIOError);
    }
    if (regularisation_ < 0)
    {
        FatalIOErrorInFunction(controls)
            << "scalarAndersonRegularisation must be non-negative"
            << exit(FatalIOError);
    }
    if (maxCoefficientNorm_ <= 0)
    {
        FatalIOErrorInFunction(controls)
            << "scalarAndersonMaxCoefficientNorm must be positive"
            << exit(FatalIOError);
    }
    if (maxHistoryLengthRatio_ < 1)
    {
        FatalIOErrorInFunction(controls)
            << "scalarAndersonMaxHistoryLengthRatio must be at least one"
            << exit(FatalIOError);
    }
    if (minHistoryAngle_ <= 0 || minHistoryAngle_ > 1)
    {
        FatalIOErrorInFunction(controls)
            << "scalarAndersonMinHistoryAngle must be in (0,1]"
            << exit(FatalIOError);
    }
    if (maxPredictedGain_ <= 0 || maxPredictedGain_ > 1)
    {
        FatalIOErrorInFunction(controls)
            << "scalarAndersonMaxPredictedGain must be in (0,1]"
            << exit(FatalIOError);
    }
    if (maxStepRatio_ <= 0)
    {
        FatalIOErrorInFunction(controls)
            << "scalarAndersonMaxStepRatio must be positive"
            << exit(FatalIOError);
    }
    if (restartResidualGrowth_ <= 1)
    {
        FatalIOErrorInFunction(controls)
            << "scalarAndersonRestartResidualGrowth must be greater than one"
            << exit(FatalIOError);
    }

    if (enabled_)
    {
        Info<< "Reduced scalar Anderson coupling: on, depth=" << depth_
            << ", starts at iteration=" << startIteration_
            << ", regularisation=" << regularisation_
            << ", max coefficient norm=" << maxCoefficientNorm_
            << ", QR length ratio=" << maxHistoryLengthRatio_
            << ", QR min angle=" << minHistoryAngle_
            << ", max predicted gain=" << maxPredictedGain_
            << ", max step ratio=" << maxStepRatio_
            << ", restart growth=" << restartResidualGrowth_ << endl;
    }
    else
    {
        Info<< "Reduced scalar Anderson coupling: off" << endl;
    }
}


// Build a constant orthonormal basis for the elemental mass-fraction rows.
// Project only AA changes: the ordinary species sweep remains free to
// transport elements. No chemistry/PDE solve or density-specific EOS is used.
void scalarAndersonMixer::initialiseElementProjection
(
    const CanteraMixture& mixture,
    const PtrList<volScalarField>& Y
)
{
    candidateMixture_=&mixture;
    if (speciesMetric_)
    {
        // Freeze the metric for the run, hence for every stored secant.
        // Hellinger linearization at each species' volume RMS reference.
        // Only the LS metric changes: accelerated variables remain linear Yi.
        const scalar volume=gSum(mesh_.V());
        speciesMetricWeights_.setSize(Y.size());
        forAll(Y,i)
        {
            const scalar rms=sqrt(gSum(mesh_.V()*sqr(Y[i].primitiveField()))/volume);
            speciesMetricWeights_[i]=0.25/max(rms,speciesMetricFloor_);
            Info<< "AA fixed species metric: species=" << Y[i].name()
                << " RMS=" << rms << " weight=" << speciesMetricWeights_[i] << endl;
        }
    }
    if (!preserveElements_) return;
    const auto gas = const_cast<CanteraMixture&>(mixture).CanteraGas();
    DynamicList<scalarField> basis;
    for (label e=0; e<label(gas->nElements()); ++e)
    {
        scalarField row(Y.size(),0);
        forAll(Y,i)
        {
            const auto s=gas->speciesIndex(Y[i].name());
            row[i]=gas->nAtoms(s,e)*gas->atomicWeight(e)/gas->molecularWeight(s);
        }
        for (label pass=0; pass<2; ++pass)
            forAll(basis,j) row-=sum(row*basis[j])*basis[j];
        const scalar norm=sqrt(sum(sqr(row)));
        if (norm > 1e-12) basis.append(row/norm);
    }
    elementBasis_.setSize(basis.size());
    forAll(basis,j) elementBasis_[j]=basis[j];
    Info<< "AA elemental projection: rank=" << basis.size()
        << ", raw elemental composition preserved cellwise" << endl;
}

void scalarAndersonMixer::projectSpecies(scalarField& state) const
{
    if (!preserveElements_) return;
    const label nCells=mesh_.nCells();
    forAll(elementBasis_,e)
    {
        const scalarField& row=elementBasis_[e];
        for (label cell=0;cell<nCells;++cell)
        {
            scalar dot=0;
            forAll(row,i) dot+=row[i]*state[(i+1)*nCells+cell];
            forAll(row,i) state[(i+1)*nCells+cell]-=dot*row[i];
        }
    }
}


void scalarAndersonMixer::projectSpeciesCorrection
(
    scalarField& state,
    const PtrList<volScalarField>& Y
) const
{
    if (!preserveElements_) return;
    if (!weightedElementProjection_) {projectSpecies(state);return;}
    const label n=Y.size(),m=elementBasis_.size(),cells=mesh_.nCells();
    std::vector<double> basis(n*m),d(n),y(n);
    for (label e=0;e<m;++e)
        for (label i=0;i<n;++i)basis[e*n+i]=elementBasis_[e][i];
    ElementConservativeProjection projection(n,m,basis);
    scalar error=0;
    label failed=0;
    for (label c=0;c<cells;++c)
    {
        for (label i=0;i<n;++i)
        {
            d[i]=state[(i+1)*cells+c];
            y[i]=Y[i][c];
        }
        if (!projection.project(d,y,1e-12))
        {
            // Discard the whole cell correction if the equality solve fails.
            // This is an AA admissibility guard, not field clipping.
            ++failed;
            for (label b=0;b<state.size()/cells;++b)state[b*cells+c]=0;
        }
        else
        {
            error=max(error,scalar(projection.error()));
            for (label i=0;i<n;++i)state[(i+1)*cells+c]=d[i];
        }
    }
    reduce(error,maxOp<scalar>());
    reduce(failed,sumOp<label>());
    Info<< "AA weighted elemental projection: maxBasisError=" << error
        << " failedCells=" << failed << endl;
}

// All four flow components use the same coefficients as ha and species.
// Scales are fixed for the entire run, hence throughout every history window.
void scalarAndersonMixer::packFlow(scalarField& state,label block) const
{
    if (!coupledFlow_) return;
    const auto& U=mesh_.lookupObject<volVectorField>("U");
    const auto& p=mesh_.lookupObject<volScalarField>("p");
    const label n=mesh_.nCells();
    forAll(U,c)
    {
        for (label d=0;d<3;++d) state[(block+d)*n+c]=U[c][d]/velocityScale_;
        state[(block+3)*n+c]=p[c]/pressureScale_;
    }
}

scalarField scalarAndersonMixer::packState
(
    const volScalarField& he,
    const PtrList<volScalarField>& Y
) const
{
    const label nCells = mesh_.nCells();
    scalarField state((Y.size() + 1 + (coupledFlow_ ? 4 : 0))*nCells, 0.0);

    forAll(he, celli)
    {
        state[celli] = he[celli]/enthalpyScale_;
    }

    forAll(Y, specieI)
    {
        const label offset = (specieI + 1)*nCells;
        forAll(Y[specieI], celli)
        {
            state[offset + celli] = Y[specieI][celli];
        }
    }
    packFlow(state,Y.size()+1);
    return state;
}


scalar scalarAndersonMixer::weightedDot
(
    const scalarField& a,
    const scalarField& b
) const
{
    const label nCells = mesh_.nCells();
    const label nFields = a.size()/nCells;
    scalar result = 0.0;

    for (label fieldI = 0; fieldI < nFields; ++fieldI)
    {
        const label offset = fieldI*nCells;
        const scalar metricWeight =
            fieldI>0 && fieldI<=speciesMetricWeights_.size()
          ? speciesMetricWeights_[fieldI-1] : scalar(1);
        forAll(mesh_.V(), celli)
        {
            result +=
                metricWeight*mesh_.V()[celli]*a[offset + celli]*b[offset + celli];
        }
    }
    reduce(result, sumOp<scalar>());
    return result;
}


bool scalarAndersonMixer::solveFilteredQR
(
    const scalarField& residual,
    DynamicList<label>& retainedIndices,
    scalarField& coefficients
) const
{
    const label nHistory = deltaResidualHistory_.size();
    retainedIndices.clear();
    coefficients.clear();
    if (!nHistory)
    {
        return false;
    }

    List<scalarField> orthogonalBasis(nHistory);
    const scalar newestNorm = sqrt
    (
        max
        (
            weightedDot
            (
                deltaResidualHistory_[nHistory - 1],
                deltaResidualHistory_[nHistory - 1]
            ),
            scalar(0)
        )
    );

    // Select recent, independent columns first.  Modified Gram-Schmidt is
    // repeated once to prevent loss of orthogonality when a transported front
    // produces nearly parallel residual differences.
    for (label historyI = nHistory; historyI-- > 0;)
    {
        const scalar columnNorm = sqrt
        (
            max
            (
                weightedDot
                (
                    deltaResidualHistory_[historyI],
                    deltaResidualHistory_[historyI]
                ),
                scalar(0)
            )
        );
        const scalar lengthRatio =
            columnNorm/(newestNorm + VSMALL);

        if
        (
            columnNorm <= VSMALL
         || lengthRatio > maxHistoryLengthRatio_
         || lengthRatio < 1.0/maxHistoryLengthRatio_
        )
        {
            continue;
        }

        scalarField orthogonalColumn(deltaResidualHistory_[historyI]);
        for (label passI = 0; passI < 2; ++passI)
        {
            forAll(retainedIndices, basisI)
            {
                const scalar projection = weightedDot
                (
                    orthogonalBasis[basisI],
                    orthogonalColumn
                );
                orthogonalColumn -=
                    projection*orthogonalBasis[basisI];
            }
        }

        const scalar orthogonalNorm = sqrt
        (
            max
            (
                weightedDot(orthogonalColumn, orthogonalColumn),
                scalar(0)
            )
        );
        const scalar angleSine = orthogonalNorm/(columnNorm + VSMALL);
        if (angleSine < minHistoryAngle_)
        {
            continue;
        }

        const label basisI = retainedIndices.size();
        retainedIndices.append(historyI);
        orthogonalBasis[basisI].transfer(orthogonalColumn);
        orthogonalBasis[basisI] /= orthogonalNorm;
    }

    const label nRetained = retainedIndices.size();
    if (!nRetained)
    {
        return false;
    }

    // Form the small R factor and Q^T r.  The columns are ordered newest
    // first; the least-squares solution is invariant to this permutation.
    List<scalarField> augmentedQR(2*nRetained);
    scalarField augmentedRhs(2*nRetained, 0.0);
    scalar meanColumnNormSqr = 0.0;
    forAll(augmentedQR, rowI)
    {
        augmentedQR[rowI].setSize(nRetained, 0.0);
    }
    for (label colI = 0; colI < nRetained; ++colI)
    {
        const scalarField& column =
            deltaResidualHistory_[retainedIndices[colI]];
        meanColumnNormSqr += weightedDot(column, column);
        for (label rowI = 0; rowI <= colI; ++rowI)
        {
            augmentedQR[rowI][colI] =
                weightedDot(orthogonalBasis[rowI], column);
        }
        augmentedRhs[colI] =
            weightedDot(orthogonalBasis[colI], residual);
    }

    // Preserve the existing relative Tikhonov regularisation without forming
    // normal equations.  QR is applied to [R; sqrt(lambda) I].
    meanColumnNormSqr /= scalar(nRetained);
    const scalar sqrtRegularisation = sqrt
    (
        regularisation_*(meanColumnNormSqr + VSMALL)
    );
    for (label rowI = 0; rowI < nRetained; ++rowI)
    {
        augmentedQR[nRetained + rowI][rowI] = sqrtRegularisation;
    }

    for (label colI = 0; colI < nRetained; ++colI)
    {
        for (label rowI = colI + 1; rowI < 2*nRetained; ++rowI)
        {
            const scalar upper = augmentedQR[colI][colI];
            const scalar lower = augmentedQR[rowI][colI];
            if (mag(lower) <= VSMALL)
            {
                continue;
            }
            const scalar radius = sqrt(sqr(upper) + sqr(lower));
            if (radius <= VSMALL)
            {
                return false;
            }
            const scalar cosine = upper/radius;
            const scalar sine = lower/radius;
            for (label entryI = colI; entryI < nRetained; ++entryI)
            {
                const scalar oldUpper = augmentedQR[colI][entryI];
                const scalar oldLower = augmentedQR[rowI][entryI];
                augmentedQR[colI][entryI] =
                    cosine*oldUpper + sine*oldLower;
                augmentedQR[rowI][entryI] =
                   -sine*oldUpper + cosine*oldLower;
            }
            const scalar oldUpperRhs = augmentedRhs[colI];
            const scalar oldLowerRhs = augmentedRhs[rowI];
            augmentedRhs[colI] =
                cosine*oldUpperRhs + sine*oldLowerRhs;
            augmentedRhs[rowI] =
               -sine*oldUpperRhs + cosine*oldLowerRhs;
        }
    }

    coefficients.setSize(nRetained, 0.0);
    for (label rowI = nRetained; rowI-- > 0;)
    {
        const scalar diagonal = augmentedQR[rowI][rowI];
        if (mag(diagonal) <= VSMALL)
        {
            return false;
        }
        scalar value = augmentedRhs[rowI];
        for (label colI = rowI + 1; colI < nRetained; ++colI)
        {
            value -= augmentedQR[rowI][colI]*coefficients[colI];
        }
        coefficients[rowI] = value/diagonal;
    }
    return true;
}


void scalarAndersonMixer::appendHistory
(
    const scalarField& deltaResidual,
    const scalarField& deltaOutput
)
{
    if (deltaResidualHistory_.size() == depth_)
    {
        for (label historyI = 1; historyI < depth_; ++historyI)
        {
            deltaResidualHistory_[historyI - 1].transfer
            (
                deltaResidualHistory_[historyI]
            );
            deltaOutputHistory_[historyI - 1].transfer
            (
                deltaOutputHistory_[historyI]
            );
        }
        deltaResidualHistory_.setSize(depth_ - 1);
        deltaOutputHistory_.setSize(depth_ - 1);
    }

    const label historyI = deltaResidualHistory_.size();
    deltaResidualHistory_.setSize(historyI + 1);
    deltaOutputHistory_.setSize(historyI + 1);
    deltaResidualHistory_[historyI] = deltaResidual;
    deltaOutputHistory_[historyI] = deltaOutput;
}


void scalarAndersonMixer::retainHistory
(
    const DynamicList<label>& retainedIndices
)
{
    List<bool> retain(deltaResidualHistory_.size(), false);
    forAll(retainedIndices, retainedI)
    {
        retain[retainedIndices[retainedI]] = true;
    }

    List<scalarField> filteredResidualHistory(retainedIndices.size());
    List<scalarField> filteredOutputHistory(retainedIndices.size());
    label filteredI = 0;
    forAll(retain, historyI)
    {
        if (retain[historyI])
        {
            filteredResidualHistory[filteredI].transfer
            (
                deltaResidualHistory_[historyI]
            );
            filteredOutputHistory[filteredI].transfer
            (
                deltaOutputHistory_[historyI]
            );
            ++filteredI;
        }
    }
    deltaResidualHistory_.transfer(filteredResidualHistory);
    deltaOutputHistory_.transfer(filteredOutputHistory);
}


void scalarAndersonMixer::restartHistory()
{
    deltaResidualHistory_.clear();
    deltaOutputHistory_.clear();
}


void scalarAndersonMixer::begin
(
    const volScalarField& he,
    const PtrList<volScalarField>& Y
)
{
    input_ = packState(he, Y);
    inputStored_ = true;
}


bool scalarAndersonMixer::mix
(
    volScalarField& he,
    PtrList<volScalarField>& Y,
    const volScalarField& T
)
{
    if (!active())
    {
        return false;
    }
    if (!inputStored_)
    {
        FatalErrorInFunction
            << "begin() was not called before mix()"
            << exit(FatalError);
    }

    scalarField output(packState(he, Y));
    const scalarField rawOutput(output);
    // Do not store inadmissible observations in the secant history. This is
    // particularly important for EDM with strictSpeciesSum disabled: its raw
    // sweep may be far from sum(Y)=1. AA must neither hide that defect with
    // normalisation nor attempt to repair it by subtracting from one species.
    const scalar speciesTolerance=1e-10;
    label badRaw=!aaSafety::speciesValid(output,mesh_.nCells(),Y.size(),
                                        speciesTolerance);
    label badInput=!aaSafety::speciesValid(input_,mesh_.nCells(),Y.size(),
                                          speciesTolerance);
    forAll(output,i) if (!std::isfinite(output[i])) badRaw=1;
    forAll(input_,i) if (!std::isfinite(input_[i])) badInput=1;
    reduce(badRaw,maxOp<label>());
    reduce(badInput,maxOp<label>());
    if (badRaw || badInput)
    {
        restartHistory();
        previousStored_=false;
        previousRawResidualNorm_=GREAT;
        inputStored_=false;
        Info<< "Reduced scalar Anderson: depth=0/" << depth_
            << ", raw residual=unavailable, status="
            << (badRaw ? "rejected-raw-species-or-state" : "restart-input-species-or-state")
            << endl;
        return false;
    }
    scalarField residual(output - input_);
    projectSpecies(residual);
    const scalar rawStateResidualNorm=sqrt(weightedDot(residual,residual));
    if (conservationMetric_)
    {
        const label nCells=mesh_.nCells();
        if (conservationResidual_.size()!=2*nCells)
            FatalErrorInFunction << "Missing mass/carbon conservation residuals"
                << exit(FatalError);
        if (conservationWeights_.empty())
        {
            conservationWeights_.setSize(2,0);
            for (label b=0;b<2;++b)
            {
                scalarField block(nCells,0);
                forAll(block,c) block[c]=conservationResidual_[b*nCells+c];
                const scalar norm=sqrt(weightedDot(block,block));
                conservationWeights_[b]=max(rawStateResidualNorm,scalar(1e-12))
                    /max(norm,scalar(1e-12));
            }
            Info<< "AA fixed conservation metric weights: "
                << conservationWeights_ << endl;
        }
        const label offset=residual.size();
        residual.setSize(offset+2*nCells);
        for (label b=0;b<2;++b)
            for (label c=0;c<nCells;++c)
                residual[offset+b*nCells+c]=conservationWeights_[b]
                    *conservationResidual_[b*nCells+c];
    }
    const scalar rawResidualNorm = conservationMetric_
        ? sqrt(weightedDot(residual, residual)) : rawStateResidualNorm;

    bool mixed = false;
    bool restartAfterStep = false;
    bool trustScaled = false;
    scalarField candidateRepairs;
    label nHistoryUsed = 0;
    word status("raw-history");

    const bool residualGrowthRestart =
        previousStored_
     && previousRawResidualNorm_ < GREAT/2
     && rawResidualNorm
        > restartResidualGrowth_*previousRawResidualNorm_;

    if (residualGrowthRestart)
    {
        status = "restart-growth";
        restartHistory();
    }
    else if (previousStored_)
    {
        appendHistory
        (
            residual - previousResidual_,
            output - previousOutput_
        );

        DynamicList<label> retainedIndices(depth_);
        scalarField coefficients;
        if (solveFilteredQR(residual, retainedIndices, coefficients))
        {
            nHistoryUsed = retainedIndices.size();
            const scalar coefficientNorm = sqrt(sum(sqr(coefficients)));
            if (coefficientNorm > maxCoefficientNorm_)
            {
                coefficients *= maxCoefficientNorm_/coefficientNorm;
            }

            scalarField accelerationCorrection(output.size(), 0.0);
            forAll(retainedIndices, retainedI)
            {
                accelerationCorrection -=
                    coefficients[retainedI]
                   *deltaOutputHistory_[retainedIndices[retainedI]];
            }

            projectSpeciesCorrection(accelerationCorrection,Y);
            const scalar accelerationNorm = sqrt
            (
                max
                (
                    weightedDot
                    (
                        accelerationCorrection,
                        accelerationCorrection
                    ),
                    scalar(0)
                )
            );
            const scalar stepRatio =
                accelerationNorm/(rawStateResidualNorm + VSMALL);
            if (stepRatio > maxStepRatio_)
            {
                const scalar trustScale = maxStepRatio_/stepRatio;
                coefficients *= trustScale;
                accelerationCorrection *= trustScale;
                trustScaled = true;
            }

            scalarField predictedResidual(residual);
            forAll(retainedIndices, retainedI)
            {
                predictedResidual -=
                    coefficients[retainedI]
                   *deltaResidualHistory_[retainedIndices[retainedI]];
            }
            const scalar predictedGain = sqrt
            (
                max
                (
                    weightedDot(predictedResidual, predictedResidual),
                    scalar(0)
                )
            )/(rawResidualNorm + VSMALL);

            if (predictedGain <= maxPredictedGain_)
            {
                // Limit the acceleration correction along one scalar line in
                // every cell.  The same factor is applied to ha and all
                // species in that cell, so non-negative mass fractions are
                // obtained without component clipping.  Since the linear
                // species correction has zero sum, this operation also keeps
                // its sum exactly zero.
                const label nCells = mesh_.nCells();
                scalarField cellStepScale(nCells, 1.0);
                if (coupledFlow_)
                {
                    const auto& pressure=mesh_.lookupObject<volScalarField>("p");
                    const auto& density=mesh_.lookupObject<volScalarField>("rho");
                    const label block=Y.size()+1;
                    for (label c=0;c<nCells;++c)
                    {
                        const scalar dp=pressureScale_*accelerationCorrection[(block+3)*nCells+c];
                        if (dp<0) cellStepScale[c]=min(cellStepScale[c],
                            0.9*pressure[c]/(-dp+VSMALL));
                        vector du(vector::zero);
                        for (label d=0;d<3;++d)
                            du[d]=velocityScale_*accelerationCorrection[(block+d)*nCells+c];
                        const scalar limit=0.1*sqrt(max(pressure[c]/max(density[c],scalar(VSMALL)),scalar(0)));
                        cellStepScale[c]=min(cellStepScale[c],limit/(mag(du)+VSMALL));
                    }
                }
                forAll(Y, specieI)
                {
                    const label offset = (specieI + 1)*nCells;
                    forAll(Y[specieI], celli)
                    {
                        const scalar correction =
                            accelerationCorrection[offset + celli];
                        if (correction < 0.0)
                        {
                            cellStepScale[celli] = min
                            (
                                cellStepScale[celli],
                                0.99*rawOutput[offset + celli]
                               /(-correction + VSMALL)
                            );
                        }
                    }
                }
                forAll(cellStepScale, celli)
                {
                    const scalar scale =
                        max(min(cellStepScale[celli], scalar(1)), scalar(0));
                    for (label block=0;block<output.size()/nCells;++block)
                    {
                        accelerationCorrection[block*nCells+celli]*=scale;
                    }
                }

                output = rawOutput + accelerationCorrection;
                // Final composition, including any small affine repair, must
                // be checked BEFORE Cantera inversion and BEFORE field commit.
                if (conservationAuditEnabled) candidateRepairs=output;
                label invalidSpecies=!aaSafety::prepareSpecies(output,nCells,
                    Y.size(),speciesTolerance);
                if (conservationAuditEnabled) candidateRepairs=output-candidateRepairs;
                reduce(invalidSpecies,maxOp<label>());
                label invalid=0;
                forAll(output,i) if (!std::isfinite(output[i])) ++invalid;
                if (coupledFlow_)
                    for (label c=0;c<nCells;++c)
                        if (output[(Y.size()+4)*nCells+c]<=0) ++invalid;
                reduce(invalid,sumOp<label>());
                bool invalidThermo=false;
                if (!invalid && !invalidSpecies)
                {
                    if (!candidateMixture_)
                        FatalErrorInFunction << "Missing candidate thermodynamic model"
                            << exit(FatalError);
                    const auto gas=const_cast<CanteraMixture*>(candidateMixture_)->CanteraGas();
                    std::vector<double> savedState;
                    gas->saveState(savedState);
                    scalarField candidateY(Y.size(),0);
                    const auto& rawP=mesh_.lookupObject<volScalarField>("p");
                    label bad=0;
                    for (label c=0;c<nCells;++c)
                    {
                        forAll(Y,i) candidateY[i]=output[(i+1)*nCells+c];
                        const scalar pc=coupledFlow_
                            ? pressureScale_*output[(Y.size()+4)*nCells+c] : rawP[c];
                        const scalar hc=enthalpyScale_*output[c];
                        try
                        {
                            gas->setState_TPY(max(T[c],scalar(1)),pc,candidateY.begin());
                            gas->setState_HP(hc,pc,1e-10);
                            const scalar tc=gas->temperature();
                            const scalar cp=gas->cp_mass();
                            const scalar rc=gas->density();
                            const scalar hError=mag(gas->enthalpy_mass()-hc)
                                /max(mag(hc)+mag(cp*tc),scalar(1));
                            if (!std::isfinite(tc) || tc<=0 || !std::isfinite(cp)
                             || cp<=0 || !std::isfinite(rc) || rc<=0 || hError>1e-8)
                            {++bad;break;}
                        }
                        catch (const Cantera::CanteraError&)
                        {++bad;break;}
                    }
                    gas->restoreState(savedState);
                    reduce(bad,sumOp<label>());
                    invalidThermo=bad>0;
                }
                if (invalid || invalidThermo || invalidSpecies)
                {
                    output=rawOutput;
                    status=invalidSpecies ? "rejected-species" :
                        (invalidThermo ? "rejected-thermo" : "rejected-nonfinite-or-pressure");
                    restartAfterStep=true;
                }
                mixed = !invalid && !invalidThermo && !invalidSpecies;
                if (mixed)
                {
                    status = trustScaled ? "accepted-trust" : "accepted";
                    restartAfterStep = false;
                }
            }
            else
            {
                // Reject only the accelerated proposal.  The QR-filtered
                // secant vectors remain valid observations of the raw
                // fixed-point map, so retain them and let the rolling window
                // replace stale directions.  Clearing all history here
                // traps the mixer at history=1 when a single direction
                // repeatedly falls just short of the gain safeguard.
                status = "rejected-gain-history-retained";
                restartAfterStep = false;
            }

            if (!restartAfterStep)
            {
                retainHistory(retainedIndices);
            }
        }
        else
        {
            status = "restart-qr";
            restartAfterStep = true;
        }
    }

    previousResidual_ = residual;
    previousOutput_ = rawOutput;
    previousRawResidualNorm_ = rawResidualNorm;
    previousStored_ = true;
    inputStored_ = false;

    if (restartAfterStep)
    {
        restartHistory();
        previousStored_=false;
    }

    if (mixed)
    {
        const label nCells = mesh_.nCells();

        // All ranks validated this exact scratch composition, including its
        // small sum repair and thermodynamics. Commit once; no late repair.
        forAll(Y, specieI)
        {
            const label offset = (specieI + 1)*nCells;
            forAll(Y[specieI], celli)
            {
                Y[specieI][celli] = output[offset + celli];
            }
        }

        forAll(Y, specieI)
        {
            Y[specieI].correctBoundaryConditions();
        }

        if (conservationAuditEnabled)
        {
            scalar auditRepairMax=0, auditRepairVolumeL1=0;
            List<scalarField> auditRepairs(Y.size());
            forAll(Y,i) auditRepairs[i].setSize(nCells,0);
            forAll(T, celli)
            {
                forAll(Y, specieI)
                {
                    const scalar repair=candidateRepairs[(specieI+1)*nCells+celli];
                    auditRepairs[specieI][celli]=repair;
                    auditRepairMax=max(auditRepairMax,mag(repair));
                    auditRepairVolumeL1+=mesh_.V()[celli]*mag(repair);
                }
            }
            reduce(auditRepairMax,maxOp<scalar>());
            reduce(auditRepairVolumeL1,sumOp<scalar>());
            Info<< "AuditRepair max=" << auditRepairMax << " volumeL1=" << auditRepairVolumeL1 << endl;
            const scalarField& auditRho=mesh_.lookupObject<volScalarField>("rho").primitiveField();
            forAll(Y,i)
            {
                Info<< "AuditRepairSpecies species=" << Y[i].name()
                    << " max=" << gMax(mag(auditRepairs[i]))
                    << " inventory=" << gSum(mesh_.V()*auditRho*auditRepairs[i])
                    << " inventoryL1=" << gSum(mesh_.V()*auditRho*mag(auditRepairs[i])) << endl;
            }
        }
        if (coupledFlow_)
        {
            auto& U=const_cast<volVectorField&>(mesh_.lookupObject<volVectorField>("U"));
            auto& p=const_cast<volScalarField&>(mesh_.lookupObject<volScalarField>("p"));
            const label block=Y.size()+1;
            forAll(U,c)
            {
                for (label d=0;d<3;++d) U[c][d]=velocityScale_*output[(block+d)*nCells+c];
                p[c]=pressureScale_*output[(block+3)*nCells+c];
            }
            U.correctBoundaryConditions();
            p.correctBoundaryConditions();
        }
        // The standard thermodynamic sweep recovers T after the update.
        forAll(he, celli) he[celli] = output[celli]*enthalpyScale_;
        he.correctBoundaryConditions();
    }

    Info<< "Reduced scalar Anderson: depth=" << nHistoryUsed << '/' << depth_
        << ", raw residual=" << rawResidualNorm
        << ", status=" << status << endl;

    return mixed;
}

}
