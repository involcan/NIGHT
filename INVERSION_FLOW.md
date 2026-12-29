# Inversion flow (simplified)

Diagrams use Mermaid syntax (rendered on GitHub, in VS Code with the Markdown Preview Mermaid extension, in Obsidian, etc.).

## 1. Program: from the TOML to the output files

```mermaid
flowchart TD
    A["config_*_inversion.toml<br/>[projection] [volume] [initial_model]<br/>[inversion] [[dataset]]..."] --> B["Build the initial model<br/>(topography + nodes/kernels)"]
    B --> C["Load observed datasets<br/>earthquakes, dispersion, H/V,<br/>teleseismic, gravimetry<br/>(+ Bouguer reduction)"]
    C --> D["First forward run<br/>FMM tables, dispersion maps,<br/>teleseismic fields, density grid"]
    D --> E["Model search<br/>(ModelSearch, see diagram 2)"]
    E --> F["Output files"]
    F --> F1["initial model / bestfit / best BIC (.h5, .toml)"]
    F --> F2["computed data of the best models<br/>(same format as the inputs)"]
    F --> F3["relocated hypocentres (_hypo.csv)"]
    F --> F4["chain of all evaluated models (_mcmodels.h5)"]
```

## 2. Model search (main loop)

```mermaid
flowchart TD
    S["Initial model"] --> O0["LM on the amplitudes<br/>(diagram 3)"]
    O0 --> V0["Evaluate: log-likelihood, k, n, criterion (BIC/AIC/AICc)"]
    V0 --> L{"iteration ≤ iter_max?"}
    L -- no --> Z["End: save bestfit and best criterion"]
    L -- yes --> ADD["ADD a node<br/>random position and radius"]
    ADD --> OA["LM on the amplitudes of all the nodes<br/>(diagram 3)"]
    OA --> CA{"criterion lower<br/>(or Metropolis test passed)?"}
    CA -- yes --> ACa["ACCEPT"]
    CA -- no --> RJa["REJECT: restore the previous model"]
    ACa --> REM
    RJa --> REM
    REM["REMOVE a random node<br/>(not the vertices, not the initial nodes,<br/>not the node just added)"] --> OR["LM on the amplitudes of all the nodes<br/>(diagram 3)"]
    OR --> CR{"criterion lower<br/>(or Metropolis test passed)?"}
    CR -- yes --> ACr["ACCEPT"]
    CR -- no --> RJr["REJECT: restore"]
    ACr --> L
    RJr --> L
```

The information criterion penalises extra parameters: a new node is kept only if it improves the fit by more than it costs in complexity. With `temperature` T > 0 a worse model is also accepted with probability exp(−Δ/(2T)) (Metropolis); with T = 0 only improvements are accepted.

## 3. Optimising a model (inside every move)

```mermaid
flowchart TD
    P["Candidate model"] --> CY["Cycle (max_iter_optimization)"]
    CY --> LOC["Locate earthquake hypocentres<br/>(grid search + refinement)"]
    LOC --> OPT["Levenberg-Marquardt (max_iter_lm)<br/>on the node amplitudes only<br/>weighted residuals (obs − calc) / (σ_D · σ_i)"]
    OPT --> CONV{"reduced chi² stable<br/>(linearized_tol) or<br/>non-seismic data only?"}
    CONV -- no --> CY
    CONV -- yes --> LOC2["Final relocation"]
    LOC2 --> OUT["Optimised model"]
```

Optimised parameters: the amplitudes (Vp, Vp/Vs, Vp/Rho according to `inversion_mode`) of all the nodes, initial ones and vertices included. Positions and radii never change after the creation of a node.

## 4. A single forward computation (at every model evaluation)

```mermaid
flowchart LR
    M["Model<br/>(VelocityModel)"] --> EQ["Earthquakes<br/>FMM from each station → P/S times"]
    M --> DI["Dispersion<br/>group-velocity maps<br/>→ shortest paths"]
    M --> HV["H/V<br/>Rayleigh ellipticity<br/>(1D profile below the station)"]
    M --> TE["Teleseisms<br/>plane wave (TauP) + eikonal from station<br/>→ dt between station pairs"]
    M --> GR["Gravimetry<br/>prisms of Δρ = ρ − ρ0"]
    EQ --> R["Weighted residuals<br/>(obs − calc) / (σ_D · σ_i)"]
    DI --> R
    HV --> R
    TE --> R
    GR --> R
    R --> LP["log-likelihood → reduced chi², criterion (BIC/AIC/AICc)"]
```

## Quick reference

| Item | Where |
|---|---|
| Program and output | `inversion_run.py` |
| Search loop, moves, acceptance | `model_search.py` (`search`, `optimize_all`, `_apply_move`) |
| Residuals, likelihood, parameters, forward | `inversion.py` |
| Removable nodes | `Inversion._removable_nodes` (`inversion.py`) |
| Datasets and forward | `datasets.py`, `forward.py` |
