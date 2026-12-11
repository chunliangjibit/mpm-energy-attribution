# Independent transfer audit protocol

## Scope

This audit isolates the particle-grid transfer step in a 1D periodic, force-free setting. It verifies:
- Energy and momentum conservation under pure advection
- Consistency of the scatter-gather round trip
- Comparison against an analytic reference trajectory

**What this audit covers:**
- 1D periodic transfer under preset velocity fields
- Zero-stress transport (no elastic forces, contact, or boundaries)
- Independent NumPy implementation, re-derived from equations

**What this audit does not cover:**
- Axisymmetric geometry
- Elastic constitutive models
- Production solver features (contact, friction, complex materials)
- Independent-team reproduction (same research group)

The implementation in `run_transfer_audit.py` is self-contained and shares no code with the production solver.

## Configuration

**Domain:** 1D periodic, dimensionless length L = 1, total mass 1.

**Velocity field:**
```
v₀(X) = 1 + 0.1·sin(2πX) + 0.025·cos(6πX)
```

**Exact solution:**
```
x*(X,t) = X + t·v₀(X)
v*(X,t) = v₀(X)
```

**Resolutions:** 16, 32, 64 cells  
**Phase shifts:** 0.137, 0.381, 0.733  
**Time window:** t ∈ [0.125, 0.375]  
**Particles per cell:** 2  

## Acceptance criteria

The audit checks:
1. Energy conservation: cumulative scatter loss and gather fit residual
2. Momentum preservation: position and velocity RMS error relative to analytic trajectory
3. Auxiliary field consistency: cumulative delta from independent all-node assembly

A case passes if all metrics stay below preset thresholds over the recorded time window.

## Reference

The analytic trajectory serves as the reference. No external simulation data is injected.
