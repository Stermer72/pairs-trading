class KalmanHedgeRatio:
    """
    Tracks a slowly-drifting hedge ratio beta using a scalar Kalman filter.

    The state-space model (two equations that define the whole system):

        State transition : beta_t  = beta_{t-1} + w_t        w_t ~ N(0, Q)
        Observation      : A_t  = beta_t * B_t  + v_t      v_t ~ N(0, R)

    beta is the hidden state we want (the hedge ratio).
    A and B are the observable prices.
    Q (process noise) controls how fast beta is allowed to drift.
    R (observation noise) controls how noisy the price signal is.

    At each bar the filter does two steps:

        Predict step: uncertainty grows because beta might have shifted:
            P_pred = P + Q

        Update step: new prices arrive and sharpen the estimate:
            innovation = A_t - beta * B_t         # the "spread" using the prior beta
            S          = B_t^2 * P_pred + R       # innovation variance
            K          = P_pred * B_t / S         # Kalman gain (0 < K*B_t < 1)
            beta       = beta + K * innovation    # pull beta toward what prices imply
            P          = (1 - K * B_t) * P_pred   # uncertainty shrinks after the update

    The innovation (A_t - beta_prior * B_t) is returned from update() and is what
    you collect as the "spread series" for the z-score.  It uses the prior beta
    (before this bar's update), which is the standard approach: the spread
    represents the surprise in A relative to yesterday's beta estimate.
    """

    def __init__(self, process_noise: float = 1e-4, obs_noise: float = 1e-2):
        """
        Args:
            process_noise (Q): variance of beta's drift per bar.
                               Smaller -> beta moves more slowly.
            obs_noise     (R): variance of A's residual around beta*B.
                               Larger -> trust each new bar less, giving a smoother beta.
        """
        self.Q = process_noise
        self.R = obs_noise
        self.beta = 0.0   # current beta estimate; converges within the first few bars
        self.P = 1.0      # current estimation uncertainty; starts high (very uncertain)

    def update(self, a: float, b: float) -> float:
        """
        Processes one new bar (prices a and b) and updates the hedge ratio.

        Returns the innovation: A_t - beta_prior * B_t.
        This is the spread for this bar; collected across bars it
        builds the spread series for the rolling z-score.
        """
        if b == 0:
            return 0.0

        # Predict: add process noise to grow uncertainty
        P_pred = self.P + self.Q

        # Compute the innovation using the PRIOR beta (before this update)
        innovation = a - self.beta * b

        # Kalman gain: balance between prior and new observation
        S = b ** 2 * P_pred + self.R
        K = P_pred * b / S

        # Update beta and uncertainty
        self.beta = self.beta + K * innovation
        self.P = (1 - K * b) * P_pred

        return innovation
