# Model Components

- Slow expert: pi0.5 with tactile-conditioned expert routing.
- Shared guidance: signed transient motion and cumulative magnitude from simulator markers.
- Fast expert: left/right tactile RGB windows with five frames at 128 x 128 resolution.
- Temporal encoder: GRU over each five-frame window.
- Refinement: time-domain residual prediction, DCT filtering to modes 0-7, and inverse DCT reconstruction.
- Action horizon: 50 steps; executed prefixes are task-specific.
