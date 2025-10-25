import os
import torch
import numpy as np
import pandas as pd
import scipy.sparse as sp
from torch.utils.data import Dataset
import torch

class CoraDataset(Dataset):
    def __init__(self,root,transform=None):
        #初始化Cora数据集
        #：param root:数据集根目录
        #：param transform:数据转换函数
        self.root = root
        self.transform = transform
        #加载特征，标签和图结构
        self.features,self.labels,self.adjacency = self.__load_data()
    def __load_data(self):
        #加载节点特征和标签
        content_file = os.path.join(self.root,'cora.content')
        data = np.genfromtxt(content_file,dtype=np.dtype(str))
        #提取特征，标签，节点列表（最后一列是标签，前面的是特征）
        features = torch.FloatTensor(np.array(data[:, 1:-1],dtype=np.float32))
        #提取标签并映射为数字
        label_to_idx = {label:i for i,label in enumerate(sorted(set(data[:, -1])))}
        labels = torch.LongTensor([label_to_idx[label] for label in data[:, -1] ])
        #加载图的邻接关系
        nodes = data[:, 0] #所有节点的原始ID

        #建立“原始节点ID——>新索引（0开始）”的映射
        node_to_idx = {node: i for i,node in enumerate(nodes)}

        #处理边数据，替换为新索引
        cites_file = os.path.join(self.root,'cora.cites')
        edges = np.genfromtxt(cites_file,dtype=np.int32)
        edges = np.array([[node_to_idx[str(src)], node_to_idx[str(dst)]] for src, dst in edges])

        num_nodes = features.shape[0]
        #构建邻接矩阵
        adjacency = sp.csr_matrix(
            (np.ones(edges.shape[0]),(edges[:, 0],edges[:, 1])),
                                  shape=(num_nodes,num_nodes),
                                  dtype=np.float32)
        #对称化邻接矩阵
        adjacency = adjacency + adjacency.T.multiply(adjacency.T > adjacency) - adjacency.multiply(adjacency.T > adjacency)

        return features,labels,adjacency
    
    def __getitem__(self, idx):
        #获取单个样本
        #：param idx:样本索引
        #：return：特征，标签
        feature = self.features[idx]
        label = self.labels[idx]
        if self.transform:
            feature = self.transform(feature)
        return feature, label
    def __len__(self):
        #返回样本总数
        #:return:样本数量
        return self.features.shape[0]
dataset = CoraDataset(root='/home/huarui/111/cora_dataset')
print(f"数据集样本数量：{len(dataset)}")
feature, label = dataset[0]
print(f"第一个样本特征形状: {feature.shape},标签:{label}")