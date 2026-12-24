from functools import lru_cache

import spconv.pytorch as spconv
import torch
from torch import Tensor
from torch.func import functional_call


@lru_cache
def layer(width_in: int, width_out: int) -> spconv.SubMConv3d:
    return spconv.SubMConv3d(
        width_in, width_out, 3, bias=False, indice_key="neighbours"
    )


def spconv_table(cells: Tensor, crops: Tensor) -> spconv.SparseConvTensor:
    places = torch.cat([crops[:, None], cells], 1).int()
    nothing = torch.empty(len(cells), 0, device=cells.device)
    shape = (cells.amax(0) + 1).tolist()
    return spconv.SparseConvTensor(nothing, places, shape, int(crops[-1]) + 1)


def multiply_with_spconv(
    values: Tensor, weight: Tensor, table: spconv.SparseConvTensor
) -> Tensor:
    width_in, width_out = values.shape[1], weight.shape[0]
    cube = weight.to(values.dtype).view(width_out, 3, 3, 3, width_in)
    answer = functional_call(
        layer(width_in, width_out), {"weight": cube}, (table.replace_feature(values),)
    )
    return answer.features
