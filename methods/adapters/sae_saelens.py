"""Interface to a caller-supplied dense JumpReLU dictionary."""

from .base import SAEAdapter


class SAELensAdapter(SAEAdapter):
    def __init__(self, sae):
        self.sae = sae
        self.sae.eval()

    def encode(self, hidden_states):
        return self.sae.encode(hidden_states.to(self.sae.device))

    def decode(self, latents):
        return self.sae.decode(latents.to(self.sae.device))

    @property
    def latent_dim(self):
        return self.sae.cfg.d_sae

    @property
    def d_model(self):
        return self.sae.cfg.d_in

    @property
    def sparsity_mode(self):
        return "jumprelu"

    @property
    def decoder_directions(self):
        return self.sae.W_dec  # [d_sae, d_model], rows are features

    @property
    def device(self):
        return self.sae.device
