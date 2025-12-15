import torch
import torch.nn as nn
import MinkowskiEngine as ME
from network.Mink import Mink_unet as unet3d
from sklearn.metrics import roc_auc_score
import torch.nn.functional as F
import math



class CASL_AD(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CASL_AD, self).__init__()
        self.backbone = unet3d(in_channels=in_channels, out_channels=out_channels, arch='MinkUNet34C')
        self.cls_head = nn.Sequential(
            nn.Linear(out_channels+1, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.PReLU(),
            nn.Dropout(0.5),
            nn.Linear(out_channels, 16),
            nn.BatchNorm1d(16),
            nn.PReLU(),
            nn.Dropout(0.5),
            nn.Linear(16, 2)
        )

        self.weight_initialization()
        self.loss_ce = nn.CrossEntropyLoss()

    def weight_initialization(self):
        for m in self.modules():
            if isinstance(m, ME.MinkowskiConvolution):
                ME.utils.kaiming_normal_(m.kernel, mode="fan_out", nonlinearity="relu")

            if isinstance(m, ME.MinkowskiBatchNorm):
                nn.init.constant_(m.bn.weight, 1)
                nn.init.constant_(m.bn.bias, 0)

    def forward(self,  feat_voxel, feat_voxel2, xyz_voxel, v2p_v1, curvature_original):
        cuda_cur_device = torch.cuda.current_device()
        inputs_xyz = ME.SparseTensor(feat_voxel2, xyz_voxel, device='cuda:{}'.format(cuda_cur_device))
        inputs = ME.SparseTensor(
            features=feat_voxel,
            coordinate_map_key=inputs_xyz.coordinate_map_key,
            coordinate_manager=inputs_xyz.coordinate_manager, device='cuda:{}'.format(cuda_cur_device)
        )
        voxel_feat = self.backbone(inputs, inputs_xyz)
        point_feat = voxel_feat.F[v2p_v1]
        pred_offset = self.cls_head(torch.cat([point_feat, curvature_original],dim=1))

        return pred_offset

    def test_inference(self, feat_voxel, feat_voxel2, xyz_voxel, v2p_v1, curvature_original):
        cuda_cur_device = torch.cuda.current_device()
        inputs_xyz = ME.SparseTensor(feat_voxel2, xyz_voxel, device='cuda:{}'.format(cuda_cur_device))
        inputs = ME.SparseTensor(
            features=feat_voxel,
            coordinate_map_key=inputs_xyz.coordinate_map_key,
            coordinate_manager=inputs_xyz.coordinate_manager, device='cuda:{}'.format(cuda_cur_device)
        )
        voxel_feat = self.backbone(inputs, inputs_xyz)
        point_feat = voxel_feat.F[v2p_v1]
        pred_offset = self.cls_head(torch.cat([point_feat, curvature_original],dim=1))

        return pred_offset

def model_fn(batch, model, cfg):
    xyz_voxel = batch['xyz_voxel']
    feat_voxel = batch['feat_voxel']
    feat_voxel2 = batch['feat_voxel2']   
    v2p_index = batch['v2p_index']
    curvature_original = batch['curvature_original'].cuda()
    pred_offset = model(feat_voxel, feat_voxel2, xyz_voxel,  v2p_index, curvature_original)

    gt_labels = batch['point_labels'].cuda()
    loss = model.loss_ce(pred_offset, gt_labels.long())

    pred = pred_offset.argmax(-1)
    acc = (pred == gt_labels).sum() / float(gt_labels.size(0)) * 100


    with torch.no_grad():
        pred = {}

        visual_dict = {}
        visual_dict['loss'] = loss.item()

        meter_dict = {}
        meter_dict['loss'] = (loss.item(), pred_offset.shape[0])

    return loss, pred, visual_dict, meter_dict, acc

def eval_fn(batch, model, rate=None):
    xyz_voxel = batch['xyz_voxel']
    feat_voxel = batch['feat_voxel']
    feat_voxel2 = batch['feat_voxel2']   
    v2p_index = batch['v2p_index']
    curvature_original = batch['curvature_original'].cuda()
    
    eps = 1e-8
    with torch.no_grad():
        pred_offset = model.test_inference(feat_voxel, feat_voxel2, xyz_voxel,  v2p_index, curvature_original)
        pred_offset = F.softmax(pred_offset, dim=1)
        anomaly_score = -torch.log(pred_offset[:, 0] / (pred_offset[:, 1]+eps)).detach().cpu()
        anomaly_score = torch.nan_to_num(anomaly_score, nan=0.0, posinf=1e6, neginf=-1e6)

    if rate is None:
        rate = 0.1
    k = math.ceil(rate * anomaly_score.numel())
    top_scores, _ = torch.topk(anomaly_score, k)
    sample_score = top_scores.mean()

    return sample_score, anomaly_score.numpy()