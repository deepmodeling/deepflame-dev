Info<< "\nStarting time loop\n" << endl;

while (simple.loop(runTime))
{
    Info<< "Time = " << runTime.timeName() << nl << endl;

    #include "UEqn.H"

    if(combModelName!="ESF" && combModelName!="flareFGM"  && combModelName!="DeePFGM" && combModelName!="FSD")
    {
        #include "YEqn.H"

        #include "EEqn.H"

        chemistry->correctThermo();

        Info<< "min/max(T) = "
            << min(T).value() << ", " << max(T).value() << endl;
    }
    else
    {
        combustion->correct();
    }

    if (simple.consistent())
    {
        #include "pcEqn.H"
    }
    else
    {
        #include "pEqn.H"
    }

    Info<< "min/max(p) = " << min(p).value() << ", " << max(p).value() << endl;

    turbulence->correct();

    runTime.write();

    Info<< "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
        << "  ClockTime = " << runTime.elapsedClockTime() << " s"
        << nl << endl;
}
