import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from segment_anything.modeling import MaskDecoder, TwoWayTransformer
from smallmedseg.medsam_finetune import _decode_independent, _predict_from_embeddings
from smallmedseg.evaluation import evaluate

class ProtocolTests(unittest.TestCase):
    def test_real_decoder_independent_images_and_gradients(self):
        torch.manual_seed(42)
        decoder = MaskDecoder(transformer_dim=32,
            transformer=TwoWayTransformer(depth=1, embedding_dim=32, num_heads=4, mlp_dim=64),
            iou_head_hidden_dim=32)
        class Model: pass
        model=Model(); model.mask_decoder=decoder
        e=torch.randn(2,32,8,8); pe=torch.randn(1,32,8,8)
        sparse=torch.randn(2,2,32); dense=torch.randn(2,32,8,8)
        batched=_decode_independent(model,e,pe,sparse,dense)
        individual=_decode_independent(model,e[:1],pe,sparse[:1],dense[:1])
        torch.testing.assert_close(batched[:1],individual)
        self.assertEqual(tuple(batched.shape),(2,1,32,32))
        batched.square().mean().backward()
        self.assertTrue(any(p.grad is not None for p in decoder.parameters()))

    def test_padded_small_image_is_cropped_not_squashed(self):
        class Prompt:
            def __call__(self, **kwargs): return torch.zeros(1,2,32),torch.zeros(1,32,8,8)
        class Model:
            prompt_encoder=Prompt()
            def eval(self): return self
        item=dict(embedding=torch.zeros(32,8,8),tile_size=256,height=80,width=100)
        probability=torch.linspace(.05,.95,256).reshape(1,1,1,256).expand(1,1,256,256)
        with patch('smallmedseg.medsam_finetune._decode_independent',return_value=torch.logit(probability)):
            result=_predict_from_embeddings(Model(),[item],torch.zeros(1),torch.device('cpu'))[0]
        self.assertEqual(result.shape,(80,100))
        np.testing.assert_allclose(result,probability[0,0,:80,:100].numpy(),atol=1e-6)

    def test_image_only_evaluation_never_uses_target_box_even_for_empty_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            Image.new('RGB',(8,8)).save(root/'image.png')
            Image.new('L',(8,8)).save(root/'mask.png')
            with (root/'manifest.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['image','mask','case_id','split'])
                w.writeheader(); w.writerow(dict(image=root/'image.png',mask=root/'mask.png',case_id='a',split='test'))
            torch.save(dict(threshold=0.7,tile_size=256,stride=192,dataset='drive'),root/'model.pth')
            prob=np.full((8,8),0.6,dtype=np.float32); prob[2:4,2:4]=0.8
            with patch('smallmedseg.evaluation.medsam_tiled_probability',return_value=prob) as infer, \
                 patch('smallmedseg.evaluation.target_box',side_effect=AssertionError('test label accessed for prompt')):
                result=evaluate(root/'manifest.csv','medsam_tiled',root/'out',
                    sam_checkpoint=root/'model.pth',dataset='drive',image_size=8)
            infer.assert_called_once()
            self.assertEqual(len(infer.call_args.args),3)
            self.assertEqual(result['dice'],0.)
            self.assertEqual(result['threshold'],0.7)
            self.assertFalse(result['test_labels_used_for_prompts'])
            saved=np.asarray(Image.open(root/'out/image_evaluation.png'))>0
            np.testing.assert_array_equal(saved,prob>=0.7)

if __name__=='__main__': unittest.main()
