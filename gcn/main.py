import os
import time
from pathlib import Path
import numpy as np
import argparse

import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import Adam


class GraphConv(nn.Module):
    """
        Graph Convolutional Layer described in "Semi-Supervised Classification with Graph Convolutional Networks".

        Given an input feature representation for each node in a graph, the Graph Convolutional Layer aims to aggregate
        information from the node's neighborhood to update its own representation. This is achieved by applying a graph
        convolutional operation that combines the features of a node with the features of its neighboring nodes.

        Mathematically, the Graph Convolutional Layer can be described as follows:

            H' = f(D^(-1/2) * A * D^(-1/2) * H * W)

        where:
            H: Input feature matrix with shape (N, F_in), where N is the number of nodes and F_in is the number of 
                input features per node.
            A: Adjacency matrix of the graph with shape (N, N), representing the relationships between nodes.
            W: Learnable weight matrix with shape (F_in, F_out), where F_out is the number of output features per node.
            D: The degree matrix.
    """
    # 论文 Semi-Supervised Classification with Graph Convolutional Networks 中的图卷积层。
    # 给定节点输入特征，通过聚合邻居信息更新节点表示：
    # H' = f(D^(-1/2) * A * D^(-1/2) * H * W)。
    # H：形状为 (N, F_in) 的输入特征矩阵，N 为节点数，F_in 为每个节点的输入特征数。
    # A：形状为 (N, N) 的邻接矩阵，表示节点关系。
    # W：形状为 (F_in, F_out) 的可学习权重矩阵，F_out 为输出特征数；D 为度矩阵。
    def __init__(self, input_dim, output_dim, use_bias=False):
        super(GraphConv, self).__init__()

        # Initialize the weight matrix W (in this case called `kernel`)
        # 初始化权重矩阵 W，此处名为 kernel。
        self.kernel = nn.Parameter(torch.Tensor(input_dim, output_dim))
        nn.init.xavier_normal_(self.kernel) # Initialize the weights using Xavier initialization
        # 使用 Xavier 方法初始化权重。

        # Initialize the bias (if use_bias is True)
        # 若 use_bias 为 True，则初始化偏置。
        self.bias = None
        if use_bias:
            self.bias = nn.Parameter(torch.Tensor(output_dim))
            nn.init.zeros_(self.bias) # Initialize the bias to zeros
            # 将偏置初始化为零。

    def forward(self, input_tensor, adj_mat):
        """
        Performs a graph convolution operation.

        Args:
            input_tensor (torch.Tensor): Input tensor representing node features.
            adj_mat (torch.Tensor): Normalized adjacency matrix representing graph structure.

        Returns:
            torch.Tensor: Output tensor after the graph convolution operation.
        """
        # 执行图卷积运算。
        # 参数 input_tensor：节点特征张量；adj_mat：归一化邻接矩阵。
        # 返回值：图卷积后的输出张量。

        support = torch.mm(input_tensor, self.kernel) # Matrix multiplication between input and weight matrix
        # 将输入与权重矩阵相乘。
        output = torch.spmm(adj_mat, support) # Sparse matrix multiplication between adjacency matrix and support
        # 对邻接矩阵与 support 执行稀疏矩阵乘法。
        # Add the bias (if bias is not None)
        # 若 bias 不为 None，则加上偏置。
        if self.bias is not None:
            output = output + self.bias

        return output


class GCN(nn.Module):
    """
    Graph Convolutional Network (GCN) as described in the paper `"Semi-Supervised Classification with Graph 
    Convolutional Networks" <https://arxiv.org/pdf/1609.02907.pdf>`.

    The Graph Convolutional Network is a deep learning architecture designed for semi-supervised node 
    classification tasks on graph-structured data. It leverages the graph structure to learn node representations 
    by propagating information through the graph using graph convolutional layers.

    The original implementation consists of two stacked graph convolutional layers. The ReLU activation function is 
    applied to the hidden representations, and the Softmax activation function is applied to the output representations.
    """
    # 论文中的图卷积网络（GCN），用于图结构数据的半监督节点分类。
    # 通过图卷积层沿图结构传播信息，学习节点表示。
    # 原始模型由两层图卷积堆叠，隐藏表示使用 ReLU，输出使用 softmax。
    def __init__(self, input_dim, hidden_dim, output_dim, use_bias=True, dropout_p=0.1):
        super(GCN, self).__init__()

        # Define the Graph Convolution layers
        # 定义图卷积层。
        self.gc1 = GraphConv(input_dim, hidden_dim, use_bias=use_bias)
        self.gc2 = GraphConv(hidden_dim, output_dim, use_bias=use_bias)

        # Define the dropout layer
        # 定义 Dropout 层。
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, input_tensor, adj_mat):
        """
        Performs forward pass of the Graph Convolutional Network (GCN).

        Args:
            input_tensor (torch.Tensor): Input node feature matrix with shape (N, input_dim), where N is the number of nodes
                and input_dim is the number of input features per node.
            adj_mat (torch.Tensor): Normalized adjacency matrix of the graph with shape (N, N), representing the relationships between
                nodes.

        Returns:
            torch.Tensor: Output tensor with shape (N, output_dim), representing the predicted class probabilities for each node.
        """
        # 执行 GCN 前向传播。
        # 参数 input_tensor：形状为 (N, input_dim) 的节点特征矩阵；N 为节点数，input_dim 为输入特征数。
        # 参数 adj_mat：形状为 (N, N) 的归一化邻接矩阵。
        # 返回值：形状为 (N, output_dim) 的节点分类输出；当前实现为类别的对数概率。

        # Perform the first graph convolutional layer
        # 执行第一个图卷积层。
        x = self.gc1(input_tensor, adj_mat)
        x = F.relu(x) # Apply ReLU activation function
        # 应用 ReLU 激活函数。
        x = self.dropout(x) # Apply dropout regularization
        # 应用 Dropout 正则化。

        # Perform the second graph convolutional layer
        # 执行第二个图卷积层。
        x = self.gc2(x, adj_mat)

        # Apply log-softmax activation function for classification
        # 应用 log-softmax 激活函数，进行分类。
        return F.log_softmax(x, dim=1)


def load_cora(path='./cora', device='cpu'):
    """
    The graph convolutional operation rquires the normalized adjacency matrix: D^(-1/2) * A * D^(-1/2). This step 
    scales the adjacency matrix such that the features of neighboring nodes are weighted appropriately during 
    aggregation. The steps involved in the renormalization trick are as follows:
        - Compute the degree matrix.
        - Compute the inverse square root of the degree matrix.
        - Multiply the inverse square root of the degree matrix with the adjacency matrix.
    """
    # 图卷积需要归一化邻接矩阵 D^(-1/2) * A * D^(-1/2)，
    # 以便聚合时对邻居特征进行适当加权。步骤为：计算度矩阵、计算度的平方根倒数，
    # 再在邻接矩阵两侧乘以相应的对角矩阵。

    # Set the paths to the data files
    # 设置数据文件路径。
    content_path = os.path.join(path, 'cora.content')
    cites_path = os.path.join(path, 'cora.cites')

    # Load data from files
    # 从文件加载数据。
    content_tensor = np.genfromtxt(content_path, dtype=np.dtype(str))
    cites_tensor = np.genfromtxt(cites_path, dtype=np.int32)

    # Process features
    # 处理特征。
    features = torch.FloatTensor(content_tensor[:, 1:-1].astype(np.int32)) # Extract feature values
    # 提取特征值。
    scale_vector = torch.sum(features, dim=1) # Compute sum of features for each node
    # 计算每个节点的特征之和。
    scale_vector = 1 / scale_vector # Compute reciprocal of the sums
    # 计算各特征和的倒数。
    scale_vector[scale_vector == float('inf')] = 0 # Handle division by zero cases
    # 处理除零情况。
    scale_vector = torch.diag(scale_vector).to_sparse() # Convert the scale vector to a sparse diagonal matrix
    # 将缩放向量转换为稀疏对角矩阵。
    features = scale_vector @ features # Scale the features using the scale vector
    # 使用缩放向量缩放特征。

    # Process labels
    # 处理标签。
    classes, labels = np.unique(content_tensor[:, -1], return_inverse=True) # Extract unique classes and map labels to indices
    # 提取不同类别，并将标签映射为索引。
    labels = torch.LongTensor(labels) # Convert labels to a tensor
    # 将标签转换为张量。

    # Process adjacency matrix
    # 处理邻接矩阵。
    idx = content_tensor[:, 0].astype(np.int32) # Extract node indices
    # 提取节点索引。
    idx_map = {id: pos for pos, id in enumerate(idx)} # Create a dictionary to map indices to positions
    # 创建从索引到位置的映射字典。

    # Map node indices to positions in the adjacency matrix
    # 将节点索引映射到邻接矩阵中的位置。
    edges = np.array(
        list(map(lambda edge: [idx_map[edge[0]], idx_map[edge[1]]], 
            cites_tensor)), dtype=np.int32)

    V = len(idx) # Number of nodes
    # 节点数量。
    E = edges.shape[0] # Number of edges
    # 边数量。
    adj_mat = torch.sparse_coo_tensor(edges.T, torch.ones(E), (V, V), dtype=torch.int64) # Create the initial adjacency matrix as a sparse tensor
    # 以稀疏张量创建初始邻接矩阵。
    adj_mat = torch.eye(V) + adj_mat # Add self-loops to the adjacency matrix
    # 向邻接矩阵添加自环。

    degree_mat = torch.sum(adj_mat, dim=1) # Compute the sum of each row in the adjacency matrix (degree matrix)
    # 计算邻接矩阵各行之和，得到各节点的度。
    degree_mat = torch.sqrt(1 / degree_mat) # Compute the reciprocal square root of the degrees
    # 计算节点度的平方根倒数。
    degree_mat[degree_mat == float('inf')] = 0 # Handle division by zero cases
    # 处理除零情况。
    degree_mat = torch.diag(degree_mat).to_sparse() # Convert the degree matrix to a sparse diagonal matrix
    # 将度矩阵转换为稀疏对角矩阵。

    adj_mat = degree_mat @ adj_mat @ degree_mat # Apply the renormalization trick
    # 应用重归一化技巧。

    return features.to_sparse().to(device), labels.to(device), adj_mat.to_sparse().to(device)

def train_iter(epoch, model, optimizer, criterion, input, target, mask_train, mask_val, print_every=10):
    start_t = time.time()
    model.train()
    optimizer.zero_grad()

    # Forward pass
    # 前向传播。
    output = model(*input) 
    loss = criterion(output[mask_train], target[mask_train]) # Compute the loss using the training mask
    # 使用训练掩码计算损失。

    loss.backward()
    optimizer.step()

    # Evaluate the model performance on training and validation sets
    # 在训练集和验证集上评估模型性能。
    loss_train, acc_train = test(model, criterion, input, target, mask_train)
    loss_val, acc_val = test(model, criterion, input, target, mask_val)

    if epoch % print_every == 0:
        # Print the training progress at specified intervals
        # 按指定间隔打印训练进度。
        print(f'Epoch: {epoch:04d} ({(time.time() - start_t):.4f}s) loss_train: {loss_train:.4f} acc_train: {acc_train:.4f} loss_val: {loss_val:.4f} acc_val: {acc_val:.4f}')


def test(model, criterion, input, target, mask):
    model.eval()
    with torch.no_grad():
        output = model(*input)
        output, target = output[mask], target[mask]

        loss = criterion(output, target)
        acc = (output.argmax(dim=1) == target).float().sum() / len(target)
    return loss.item(), acc.item()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch Graph Convolutional Network')
    parser.add_argument('--epochs', type=int, default=200,
                        help='number of epochs to train (default: 200)')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='learning rate (default: 0.01)')
    parser.add_argument('--l2', type=float, default=5e-4,
                        help='weight decay (default: 5e-4)')
    parser.add_argument('--dropout-p', type=float, default=0.5,
                        help='dropout probability (default: 0.5)')
    parser.add_argument('--hidden-dim', type=int, default=16,
                        help='dimension of the hidden representation (default: 16)')
    parser.add_argument('--val-every', type=int, default=20,
                        help='epochs to wait for print training and validation evaluation (default: 20)')
    parser.add_argument('--include-bias', action='store_true',
                        help='use bias term in convolutions (default: False)')
    parser.add_argument('--no-accel', action='store_true',
                        help='disables accelerator')
    parser.add_argument('--dry-run', action='store_true',
                        help='quickly check a single pass')
    parser.add_argument('--seed', type=int, default=42, metavar='S',
                        help='random seed (default: 42)')
    args = parser.parse_args()

    use_accel = not args.no_accel and torch.accelerator.is_available()

    torch.manual_seed(args.seed)

    if use_accel:
        device = torch.accelerator.current_accelerator()
    else:
        device = torch.device('cpu')

    print(f'Using {device} device')

    # Use the original Cora files mirrored by PyGCN.
    # 使用 PyGCN 镜像中的原始 Cora 数据文件。
    cora_url = (
        'https://raw.githubusercontent.com/tkipf/pygcn/'
        '1600b5b748b3976413d1e307540ccc62605b4d6d/data/cora'
    )
    cora_dir = Path('cora')
    cora_dir.mkdir(exist_ok=True)
    for filename, sha256 in (
        ('cora.content', 'b8ebed0fd45e53995abafd1b70cf6a9fcc8f86abc5826d69b97fe6ca46e9c8ee'),
        ('cora.cites', 'ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e'),
    ):
        destination = cora_dir / filename
        if not destination.is_file():
            print(f'Downloading {filename}...')
            torch.hub.download_url_to_file(f'{cora_url}/{filename}', destination, hash_prefix=sha256)

    print('Loading dataset...')
    features, labels, adj_mat = load_cora(path=cora_dir, device=device)
    idx = torch.randperm(len(labels)).to(device)
    idx_test, idx_val, idx_train = idx[:1000], idx[1000:1500], idx[1500:]

    gcn = GCN(features.shape[1], args.hidden_dim, labels.max().item() + 1, args.include_bias, args.dropout_p).to(device)
    optimizer = Adam(gcn.parameters(), lr=args.lr, weight_decay=args.l2)
    criterion = nn.NLLLoss()

    for epoch in range(args.epochs):
        train_iter(epoch + 1, gcn, optimizer, criterion, (features, adj_mat), labels, idx_train, idx_val, args.val_every)
        if args.dry_run:
            break

    loss_test, acc_test = test(gcn, criterion, (features, adj_mat), labels, idx_test)
    print(f'Test set results: loss {loss_test:.4f} accuracy {acc_test:.4f}')