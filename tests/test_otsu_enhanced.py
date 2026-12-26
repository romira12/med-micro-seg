import unittest
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from smallmedseg.otsu_enhanced import enhanced_otsu


class EnhancedOtsuTests(unittest.TestCase):
    def test_uniform_images_do_not_invent_targets(self):
        configs = {
            'monuseg':dict(feature='hematoxylin',sigma=0.7,factor=1.,min_size=4),
            'drive':dict(feature='black_tophat',clip=0.01,radius=5,factor=1.,min_size=4),
            'busi':dict(feature='global_dark',margin=0.04,factor=0.85,min_contrast=0.08),
        }
        for d,c in configs.items():
            for value in (0,128,255):
                with self.subTest(dataset=d,value=value):
                    mask=enhanced_otsu(Image.fromarray(np.full((120,180,3),value,np.uint8)),d,c)
                    self.assertEqual(mask.shape,(256,256))
                    self.assertFalse(mask.any())

    def test_retina_black_border_is_not_vessel(self):
        y,x=np.mgrid[:256,:256]
        fov=(x-128)**2+(y-128)**2 < 105**2
        rgb=np.zeros((256,256,3),np.uint8);rgb[fov]=(190,130,80)
        vessel=fov & (np.abs(x-128)<3) & (np.abs(y-128)<75)
        rgb[vessel]=(70,35,30)
        config=dict(feature='black_tophat',clip=0.01,radius=5,factor=1.,min_size=4)
        pred=enhanced_otsu(Image.fromarray(rgb),'drive',config)
        self.assertFalse((pred&~fov).any())
        self.assertGreater((pred&vessel).sum()/vessel.sum(),0.7)
        self.assertLess(pred.sum(),fov.sum()*0.15)

    def test_ultrasound_dark_mass_survives_without_label_prompt(self):
        y,x=np.mgrid[:256,:256]
        mass=((x-128)/35)**2+((y-120)/25)**2<1
        gray=np.full((256,256),170,np.uint8);gray[mass]=35
        rgb=np.repeat(gray[...,None],3,axis=2)
        c=dict(feature='global_dark',margin=0.04,factor=0.85,min_contrast=0.08)
        pred=enhanced_otsu(Image.fromarray(rgb),'busi',c)
        dice=2*(pred&mass).sum()/(pred.sum()+mass.sum())
        self.assertGreater(dice,0.9)


if __name__=='__main__':unittest.main()
