import unittest
import torch
from torch import nn
from smallmedseg.swin_unet import SwinUNet,PatchEmbedding,PatchExpansion


class PureTransformerTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(42);torch.set_num_threads(4)

    def test_no_convolutions_and_both_attention_windows(self):
        m=SwinUNet()
        self.assertFalse(any(isinstance(x,nn.modules.conv._ConvNd) for x in m.modules()))
        shifts=[x.attn.shift_size for x in m.encoder[0]]
        self.assertEqual(shifts,[[0,0],[4,4]])

    def test_rectangular_output_and_backpropagation(self):
        m=SwinUNet(embed_dim=12,heads=(3,3,6,12))
        x=torch.rand(2,3,64,96);out=m(x)
        self.assertEqual(out.shape,(2,1,64,96))
        nn.functional.binary_cross_entropy_with_logits(out,torch.rand_like(out)).backward()
        for key in ['embedding.projection.weight','encoder.0.1.attn.qkv.weight','decoder.2.1.attn.qkv.weight','output.weight']:
            g=dict(m.named_parameters())[key].grad
            self.assertTrue(torch.isfinite(g).all() and g.abs().sum()>0,key)

    def test_batch_isolation_and_checkpoint_roundtrip(self):
        m=SwinUNet(embed_dim=12,heads=(3,3,6,12)).eval();x=torch.rand(2,3,64,64)
        with torch.no_grad():
            expected=m(x)
            self.assertTrue(torch.allclose(expected[:1],m(x[:1]),atol=1e-6))
            q=SwinUNet(embed_dim=12,heads=(3,3,6,12));q.load_state_dict(m.state_dict());q.eval()
            self.assertTrue(torch.equal(expected,q(x)))

    def test_bad_dimensions_are_rejected(self):
        with self.assertRaises(ValueError): SwinUNet()(torch.rand(1,3,65,64))

    def test_swin_t_scale_remains_convolution_free_and_hybrid_runs(self):
        m = SwinUNet(embed_dim=96, depths=(2, 2, 6, 2), heads=(3, 6, 12, 24), pretrained=False, pretrained_norm=True)
        self.assertFalse(any(isinstance(x, nn.modules.conv._ConvNd) for x in m.modules()))
        out = m(torch.rand(1, 3, 64, 64))
        self.assertEqual(out.shape, (1, 1, 64, 64))
        from smallmedseg.models import ResNetTransUNet
        hyb = ResNetTransUNet(pretrained=False)
        hout = hyb(torch.rand(1, 3, 64, 64))
        self.assertEqual(hout.shape, (1, 1, 64, 64))


if __name__=='__main__':unittest.main()
