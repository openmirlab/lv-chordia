"""Native-affine InstanceNorm rewrite for the independently verified ONNX export.

Reads: torch; does not patch the ordinary Python pipeline or checkpoints."""
import torch
class NativeAffineNorm(torch.nn.Module):
    def __init__(self,eps,round_variance=True):
        super().__init__();self.eps=eps;self.round_variance=round_variance
    def forward(self,x):
        z=x.double()
        variance,mean=torch.var_mean(z,dim=(2,3),correction=0,keepdim=True)
        if self.round_variance:variance=variance.float()
        # CPU native BatchNorm uses double epsilon/inverse sqrt, then float alpha.
        alpha=torch.rsqrt(variance.double()+self.eps).float()
        # beta is rounded as native float32 affine coefficients are formed.
        beta=-(mean.float()*alpha)
        # Product of two float32 values is exact in float64; final cast simulates
        # the native fused float32 multiply-add's single output rounding.
        return (x.double()*alpha.double()+beta.double()).float()
def patch_norms(module,round_variance=True):
    count=0
    for name,child in list(module.named_children()):
        if isinstance(child,torch.nn.InstanceNorm2d):
            if child.affine or child.track_running_stats:raise ValueError('unexpected norm contract')
            setattr(module,name,NativeAffineNorm(child.eps,round_variance));count+=1
        else:count+=patch_norms(child,round_variance)
    return count
