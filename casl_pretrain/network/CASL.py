import torch
import torch.nn as nn
import MinkowskiEngine as ME
from network.Mink import Mink_unet as unet3d


class CASL(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CASL, self).__init__()
        self.backbone = unet3d(in_channels=in_channels, out_channels=out_channels, arch='MinkUNet34C')
        self.linear_offset = nn.Sequential(
            nn.Linear(out_channels+1, out_channels, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.PReLU(),
            nn.Linear(out_channels, 16, bias=False),
            nn.BatchNorm1d(16),
            nn.PReLU(),
            nn.Linear(16, 3, bias=True)
        )

        self.weight_initialization()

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
        voxel_feat = self.backbone(inputs, inputs_xyz)      # torch.Size([231487, 32])
        point_feat = voxel_feat.F[v2p_v1]       # torch.Size([231487, 32])-->torch.Size([647876, 32])
        pred_offset = self.linear_offset(torch.cat([point_feat, curvature_original],dim=1))    # torch.Size([647876, 32])-->torch.Size([647876, 1])

        return pred_offset


def model_fn(batch, model, cfg):
    xyz_voxel = batch['xyz_voxel']     
    feat_voxel = batch['feat_voxel']    
    feat_voxel2 = batch['feat_voxel2']    
    v2p_index = batch['v2p_index']      
    gt_points = batch['xyz_original'].cuda()
    curvature_original = batch['curvature_original'].cuda()
    pred_points = model(feat_voxel, feat_voxel2, xyz_voxel,  v2p_index, curvature_original)

    l1_loss = torch.mean(torch.abs(pred_points - gt_points))
    l2_loss = torch.mean((pred_points - gt_points) ** 2)

    loss = l1_loss + l2_loss

    with torch.no_grad():
        pred = {}

        visual_dict = {}
        visual_dict['loss'] = loss.item()

        meter_dict = {}
        meter_dict['loss'] = (loss.item(), pred_points.shape[0])

    return loss, pred, visual_dict, meter_dict