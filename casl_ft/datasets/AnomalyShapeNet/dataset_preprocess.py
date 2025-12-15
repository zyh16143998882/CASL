import math
import glob
import torch
import random
import numpy as np
from scipy.spatial import cKDTree
import open3d as o3d
from torch.utils.data import DataLoader
import MinkowskiEngine as ME
import datasets.AnomalyShapeNet.transform as aug_transform
import os
import re

class Dataset:
    def __init__(self, cfg):
        self.batch_size = cfg.batch_size
        self.dataset_workers = cfg.num_works
        self.data_repeat = cfg.data_repeat
        self.voxel_size = cfg.voxel_size
        self.mask_num = cfg.mask_num

        self.category = cfg.category
        self.category_list = os.listdir('data/Anomaly-ShapeNet-v2/dataset/pcd/')
        assert self.category in self.category_list

        data_list = glob.glob("data/Anomaly-ShapeNet-v2/dataset/obj/{}/*.obj".format(self.category))

        is_train = re.compile(r'template')
        self.train_file_list = list(filter(is_train.search, data_list))
        self.train_file_list.sort()
        self.train_file_list = self.train_file_list * self.data_repeat

        self.test_file_list = glob.glob("data/Anomaly-ShapeNet-v2/dataset/pcd/{}/test/*.pcd".format(self.category))
        self.test_file_list.sort()

        self.NormalizeCoord = aug_transform.NormalizeCoord()
        self.CenterShift = aug_transform.CenterShift(apply_z=True)
        self.RandomRotate_z = aug_transform.RandomRotate(angle=[-1, 1], axis="z", center=[0, 0, 0], p=1.0)
        self.RandomRotate_y = aug_transform.RandomRotate(angle=[-1, 1], axis="y", p=1.0)
        self.RandomRotate_x = aug_transform.RandomRotate(angle=[-1, 1], axis="x", p=1.0)
        self.SphereCropMask = aug_transform.SphereCropMask(part_num=self.mask_num)

        self.train_aug_compose = aug_transform.Compose([self.CenterShift, self.RandomRotate_z, self.RandomRotate_y, self.RandomRotate_x,
                                                        self.NormalizeCoord, self.SphereCropMask])

        self.test_aug_compose = aug_transform.Compose([self.CenterShift, self.NormalizeCoord])

    def _worker_init_fn_(self, worker_id):
        torch_seed = torch.initial_seed()
        np_seed = torch_seed // 2 ** 32 - 1
        np.random.seed(np_seed)
        random.seed(np_seed)

    def trainLoader(self):
        train_set = list(range(len(self.train_file_list)))
        self.train_data_loader = DataLoader(train_set, batch_size=self.batch_size, collate_fn=self.trainMerge,
                                            num_workers=self.dataset_workers,
                                            shuffle=True, sampler=None,
                                            drop_last=True, pin_memory=False,
                                            worker_init_fn=self._worker_init_fn_)

    def testLoader(self):
        test_set = list(range(len(self.test_file_list)))
        self.test_data_loader = DataLoader(test_set, batch_size=1, collate_fn=self.testMerge,
                                           num_workers=self.dataset_workers,
                                           shuffle=False, sampler=None,
                                           drop_last=False, pin_memory=False,
                                           worker_init_fn=self._worker_init_fn_)

    def generate_pseudo_anomaly(self, points, normals, center, distance_to_move=0.08):
        distances_to_center = np.linalg.norm(points - center, axis=1)           
        max_distance = np.max(distances_to_center)                              
        movement_ratios = 1 - (distances_to_center / max_distance)             
        movement_ratios = (movement_ratios - np.min(movement_ratios)) / (np.max(movement_ratios) - np.min(movement_ratios))    

        directions = np.ones(points.shape[0]) * np.random.choice([-1, 1])       
        movements = movement_ratios * distance_to_move * directions            
        new_points = points + np.abs(normals) * movements[:, np.newaxis]         

        return new_points

    
    def compute_curvature_covariance_vectorized(self, points, k=20):
        tree = cKDTree(points)
        _, indices = tree.query(points, k=k)
        
        neighborhoods = points[indices]  # (N, k, 3)
    
        centroids = np.mean(neighborhoods, axis=1, keepdims=True)
        centered = neighborhoods - centroids
    
        cov_matrix = np.einsum('nki,nkj->nij', centered, centered) / (k - 1)
        eigenvalues = np.linalg.eigvalsh(cov_matrix)
        
        total_variance = np.sum(eigenvalues, axis=1)
        curvature = np.zeros(len(points))
        valid = total_variance > 1e-8
        curvature[valid] = eigenvalues[valid, 0] / total_variance[valid]
        
        return curvature.reshape(-1, 1).astype(points.dtype)

    def trainMerge(self, id):
        file_name = []  
        xyz_voxel = []  
        feat_voxel = []  
        feat_voxel2 = []  
        xyz_original = []  
        xyz_shifted = []  
        v2p_index_batch = [] 
        total_voxel_num = 0  
        batch_count = [0]  
        total_point_num = 0  
        curvature_original = []  
        point_labels_list = []  
        for i, idx in enumerate(id):              
            fn_path = self.train_file_list[idx]  # get path
            file_name.append(self.train_file_list[idx])

            # #####Load data
            obj = o3d.io.read_triangle_mesh(fn_path)
            obj.compute_vertex_normals()
            coord = np.asarray(obj.vertices)
            vertex_normals = np.asarray(obj.vertex_normals)
            mask = np.ones(coord.shape[0]) * -1

            # ####Data aug
            Point_dict = {'coord': coord, 'normal': vertex_normals, 'mask': mask}
            Point_dict, centers = self.train_aug_compose(Point_dict)

            # ####Trans to numpy
            xyz = Point_dict['coord'].astype(np.float32)
            normal = Point_dict['normal'].astype(np.float32)
            mask = Point_dict['mask'].astype(np.int32)
            mask[mask == (self.mask_num + 1)] = self.mask_num - 1       

            xyz_original.append(torch.from_numpy(xyz))                 

            num_shift = 1                                               
            mask_range = np.arange(0, self.mask_num)                    
            shift_index = np.random.choice(mask_range, num_shift, replace=False)        
            mask[np.isin(mask, shift_index)] = -1                       

            shift_xyz = xyz[mask == -1].copy()                         
            shift_normal = normal[mask == -1].copy()                   
            shifted_xyz = self.generate_pseudo_anomaly(shift_xyz, shift_normal, centers[shift_index[0]], distance_to_move=np.random.uniform(0.06, 0.12))  

            new_xyz = xyz.copy()                                      

            new_xyz[mask == -1] = shifted_xyz    

            new_xyz_curvature = self.compute_curvature_covariance_vectorized(new_xyz)
            curvature_original.append(torch.from_numpy(new_xyz_curvature))

            new_feat = new_xyz_curvature

            xyz_shifted.append(torch.from_numpy(new_xyz))      

            point_labels = np.zeros_like(mask, dtype=np.int64)
            point_labels[mask == -1] = 1
            point_labels_list.append(torch.from_numpy(point_labels))

            quantized_coords, feats_all, index, inverse_index = ME.utils.sparse_quantize(new_xyz, new_feat,
                                                                                         quantization_size=self.voxel_size,
                                                                                         return_index=True,
                                                                                         return_inverse=True)   
                                                        
            _, feats_all2, _, _ = ME.utils.sparse_quantize(new_xyz, new_xyz,
                                                quantization_size=self.voxel_size,
                                                return_index=True,
                                                return_inverse=True)

            v2p_index = inverse_index + total_voxel_num         
            total_voxel_num = total_voxel_num + index.shape[0]  

            total_point_num += inverse_index.shape[0]           
            batch_count.append(total_point_num)                 

            # -------------------------------Batch -------------------------
            #  merge the scene to the batch
            xyz_voxel.append(quantized_coords)                      
            feat_voxel.append(feats_all)                            
            feat_voxel2.append(feats_all2)                           
            v2p_index_batch.append(v2p_index)                      

        # ####numpy to torch
        xyz_voxel_batch, feat_voxel_batch = ME.utils.sparse_collate(xyz_voxel, feat_voxel)  
        _, feat_voxel_batch2 = ME.utils.sparse_collate(xyz_voxel, feat_voxel2)  
        curvature_original = torch.cat(curvature_original, 0).to(torch.float32)              
        xyz_shifted = torch.cat(xyz_shifted, 0).to(torch.float32)                         
        v2p_index_batch = torch.cat(v2p_index_batch, 0).to(torch.int64)                    
        batch_count = torch.from_numpy(np.array(batch_count))                               
        point_labels = torch.cat(point_labels_list, 0).to(torch.int64)

        return {'xyz_voxel': xyz_voxel_batch, 'feat_voxel': feat_voxel_batch, 'feat_voxel2': feat_voxel_batch2, 'curvature_original': curvature_original,
                'fn': file_name, 'v2p_index': v2p_index_batch, 'xyz_shifted': xyz_shifted, 'batch_count': batch_count, 'point_labels': point_labels}

    def testMerge(self, id):
        file_name = []
        xyz_voxel = []
        feat_voxel = []
        feat_voxel2 = []
        xyz_original = []
        curvature_original = []
        v2p_index_batch = []
        labels = []

        total_voxel_num = 0
        total_point_num = 0
        batch_count = [0]
        for i, idx in enumerate(id):
            fn_path = self.test_file_list[idx]  # get path
            file_name.append(self.test_file_list[idx])

            if 'positive' in fn_path:
                pcd = o3d.io.read_point_cloud(fn_path)
                coord = np.asarray(pcd.points)
            else:
                sample_name = fn_path.split('/')[-1].split('.')[0]
                gt_mask_path = f'data/Anomaly-ShapeNet-v2/dataset/pcd/{self.category}/GT/'
                coord = np.loadtxt(gt_mask_path + sample_name + '.txt', delimiter=',')[:, 0:3]

            # ####Data aug
            Point_dict = {'coord': coord}
            Point_dict = self.test_aug_compose(Point_dict)

            # ####Trans to numpy
            xyz = Point_dict['coord'].astype(np.float32)
            # 计算原始xyz的曲率
            xyz_curvature = self.compute_curvature_covariance_vectorized(xyz)   # (17422,1)

            quantized_coords, feats_all, index, inverse_index = ME.utils.sparse_quantize(xyz, xyz_curvature,
                                                                                         quantization_size=self.voxel_size,
                                                                                         return_index=True,
                                                                                         return_inverse=True)
            _, feats_all2, _, _ = ME.utils.sparse_quantize(xyz, xyz,
                                                quantization_size=self.voxel_size,
                                                return_index=True,
                                                return_inverse=True)

            v2p_index = inverse_index + total_voxel_num
            total_voxel_num = total_voxel_num + index.shape[0]
            total_point_num += inverse_index.shape[0]
            batch_count.append(total_point_num)

            # -------------------------------Batch -------------------------
            #  merge the scene to the batch
            xyz_voxel.append(quantized_coords)
            feat_voxel.append(feats_all)
            feat_voxel2.append(feats_all2)
            xyz_original.append(torch.from_numpy(xyz))
            curvature_original.append(torch.from_numpy(xyz_curvature))
            # normal_original.append(torch.from_numpy(normal))
            v2p_index_batch.append(v2p_index)
            if 'positive' in fn_path:
                labels.append(0)
            else:
                labels.append(1)

        # ####numpy to torch
        xyz_voxel_batch, feat_voxel_batch = ME.utils.sparse_collate(xyz_voxel, feat_voxel)
        _, feat_voxel_batch2 = ME.utils.sparse_collate(xyz_voxel, feat_voxel2)  
        xyz_original = torch.cat(xyz_original, 0).to(torch.float32)
        curvature_original = torch.cat(curvature_original, 0).to(torch.float32)
        v2p_index_batch = torch.cat(v2p_index_batch, 0).to(torch.int64)
        labels = torch.from_numpy(np.array(labels))
        batch_count = torch.from_numpy(np.array(batch_count))
        return {'xyz_voxel': xyz_voxel_batch, 'feat_voxel': feat_voxel_batch, 'feat_voxel2': feat_voxel_batch2, 'xyz_original': xyz_original, 'curvature_original': curvature_original,
                'fn': file_name, 'v2p_index': v2p_index_batch, 'labels': labels, 'batch_count': batch_count}