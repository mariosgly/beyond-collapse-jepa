# Adapted from the baseline JEPA. See PROVENANCE.json.
import torch
import torch.nn.functional as F
from einops import rearrange


def vicreg_loss(prediction, target, chunks, generator):
    prediction = rearrange(prediction, "b c t h w -> (b t h w) c")
    target = rearrange(target, "b c t h w -> (b t h w) c")
    order = torch.randperm(len(prediction), device=prediction.device, generator=generator)
    mse, variance, covariance = [], [], []

    def off_diagonal(matrix):
        width = matrix.shape[0]
        return matrix.flatten()[:-1].view(width - 1, width + 1)[:, 1:].flatten()

    def statistics(values):
        centered = values - values.mean(dim=0)
        std = (centered.var(dim=0, unbiased=False) + 1e-4).sqrt()
        floor = F.relu(1 - std).mean() / 2
        matrix = (centered.T @ centered) / max(1, len(values) - 1)
        cov = off_diagonal(matrix).pow(2).sum().div(values.shape[1])
        return floor, cov

    for predicted, actual in zip(prediction[order].chunk(chunks), target[order].chunk(chunks)):
        mse.append(F.mse_loss(predicted, actual))
        pred_var, pred_cov = statistics(predicted)
        target_var, target_cov = statistics(actual)
        variance.append(pred_var + target_var)
        covariance.append(pred_cov + target_cov)
    return mse, variance, covariance


class BCS(torch.nn.Module):
    def __init__(self, num_slices=1024):
        super().__init__()
        self.num_slices = num_slices
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    @staticmethod
    def epps_pulley(x):
        # JEPALoss already gathered the global batch with autograd support.
        # integration points
        t = torch.linspace(-4, 4, 17, device=x.device)
        # theoretical CF for N(0, 1)
        exp_f = torch.exp(-0.5 * t**2)
        # ECF
        x_t = x.unsqueeze(2) * t  # (N, M, T)
        ecf = (1j * x_t).exp().mean(0)
        # weighted L2 distance
        err = exp_f * (ecf - exp_f).abs() ** 2
        T = torch.trapezoid(err, t, dim=1)
        return T

    def forward(self, x, y):
        views = torch.cat([x.unsqueeze(0), y.unsqueeze(0)], dim=0)
        with torch.no_grad():
            dev = views.device
            g = torch.Generator(device=dev)
            g.manual_seed(int(self.step) if self.training else 0)
            proj_shape = (views.size(2), self.num_slices)
            A = torch.randn(proj_shape, device=dev, generator=g)
            A /= A.norm(p=2, dim=0)
        views_A = views @ A
        if self.training:
            self.step.add_(1)
        return sum(self.epps_pulley(v).mean() for v in views_A) / len(views)

class JEPALoss(torch.nn.Module):
    def __init__(self, name, n_chunks):
        super().__init__()
        self.name = name
        self.n_chunks = n_chunks
        self.bcs = BCS(1024) if name in {"sigreg", "sigreg_contrastive"} else None
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def forward(self, prediction, target, valid):
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            prediction, target = prediction.float()[valid], target.float()[valid]
            count = len(prediction)
            if prediction.ndim == 4:
                prediction, target = prediction.unsqueeze(2), target.unsqueeze(2)

            if self.name in {"vicreg", "vicreg_contrastive"}:
                generator = torch.Generator(device=prediction.device)
                generator.manual_seed(int(self.step) if self.training else 0)
                mse, variance, covariance = vicreg_loss(prediction, target, self.n_chunks, generator)
                loss = torch.stack([2*p + 40*v + 2*c for p, v, c in zip(mse, variance, covariance)]).mean()
                metrics = {"loss": loss, "prediction": torch.stack(mse).mean(),
                           "variance": torch.stack(variance).mean(), "covariance": torch.stack(covariance).mean()}
            else:
                prediction_loss = F.mse_loss(prediction, target)
                metrics = {"loss": 2 * prediction_loss, "prediction": prediction_loss}
                if self.bcs is not None:
                    x = rearrange(prediction, "b c t h w -> b (t h w c)")
                    y = rearrange(target, "b c t h w -> b (t h w c)")
                    metrics["sigreg"] = self.bcs(x, y)
                    metrics["loss"] = metrics["loss"] + metrics["sigreg"]

            if self.name in {"prediction_infonce", "vicreg_contrastive", "sigreg_contrastive"}:
                left = F.normalize(prediction.flatten(2).mean(2), dim=1)
                right = F.normalize(target.flatten(2).mean(2), dim=1)
                logits = left @ right.T / 0.2
                pairs = torch.arange(count, device=logits.device)
                nce = F.cross_entropy(logits, pairs)
                metrics.update(contrastive=nce, retrieval=(logits.argmax(1) == pairs).float().mean())
                metrics["loss"] = metrics["loss"] + 0.1 * nce
            if self.training:
                self.step.add_(1)
            return metrics, count
