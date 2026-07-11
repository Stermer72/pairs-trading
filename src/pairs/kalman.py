class KalmanHedgeRatio:
    """
    Tracks a slowly-drifting hedge ratio β using a scalar Kalman filter.

    The state-space model (two equations that define the whole system):

        State transition : β_t  = β_{t-1} + w_t        w_t ~ N(0, Q)
        Observation      : A_t  = β_t * B_t  + v_t      v_t ~ N(0, R)

    β is the hidden state we want (the hedge ratio).
    A and B are the observable prices.
    Q (process noise) controls how fast β is allowed to drift.
    R (observation noise) controls how noisy the price signal is.

    At each bar the filter does two steps:

        Predict  — uncertainty grows because β might have shifted:
            P_pred = P + Q

        Update   — new prices arrive and sharpen the estimate:
            innovation = A_t − β * B_t          ← the "spread" using prior β
            S          = B_t² * P_pred + R       ← innovation variance
            K          = P_pred * B_t / S        ← Kalman gain (0 < K*B_t < 1)
            β          = β + K * innovation      ← pull β toward what prices imply
            P          = (1 − K * B_t) * P_pred  ← uncertainty shrinks after update

    The innovation (A_t − β_prior * B_t) is returned from update() and is what
    you collect as the "spread series" for the z-score.  It uses the prior β
    (before this bar's update), which is the standard approach — the spread
    represents the surprise in A relative to yesterday's β estimate.
    """

    def __init__(self, process_noise: float = 1e-4, obs_noise: float = 1e-2):
        """
        Args:
            process_noise (Q): variance of β's drift per bar.
                               Smaller → β moves more slowly.
            obs_noise     (R): variance of A's residual around β*B.
                               Larger → trust each new bar less, smoother β.
        """
        self.Q = process_noise
        self.R = obs_noise
        self.beta = 0.0   # current β estimate; converges within the first few bars
        self.P = 1.0      # current estimation uncertainty; starts high (very uncertain)

    def update(self, a: float, b: float) -> float:
        """
        Processes one new bar (prices a and b) and updates the hedge ratio.

        Returns the innovation: A_t − β_prior * B_t.
        This is the spread for this bar — collect these across bars to
        build the spread series for the rolling z-score.
        """
        if b == 0:
            return 0.0

        # Predict: add process noise to grow uncertainty
        P_pred = self.P + self.Q

        # Compute the innovation using the PRIOR β (before this update)
        innovation = a - self.beta * b

        # Kalman gain: balance between prior and new observation
        S = b ** 2 * P_pred + self.R
        K = P_pred * b / S

        # Update β and uncertainty
        self.beta = self.beta + K * innovation
        self.P = (1 - K * b) * P_pred

        return innovation
