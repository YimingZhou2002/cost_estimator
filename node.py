# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Optional

from fitter import DataFitter

class Node:
    # profile_data: dict[samples_per_gpu, runtime]
    # role: node role, e.g., "rollout","env".
    # samples_per_gpu: number of samples processed per GPU.
    # runtime: corresponding running time for that sample count.
    # The number of samples produced per step scales with env and rollout_epoch.
    # get_cost(samples_per_gpu) returns the corresponding runtime.
    def __init__(
        self,
        role: str,
        profile_data: dict[int, float]
    ):
        self.role = role
        self.cost_estimator = DataFitter(profile_data)
    def get_cost(self, samples_per_gpu: int) -> Optional[float]:
        return self.cost_estimator.get_value(samples_per_gpu)    
    
    def _validate_gpu_num(self, gpu_num: int) -> bool:
        raise NotImplementedError("Subclasses should implement this method to validate GPU numbers based on their specific requirements.")
        # return gpu_num % self.model_parallel_size == 0

class EnvWarmupNode(Node):
    def __init__(self, profile_data: dict[int, float]):
        super().__init__(role="env_warmup", profile_data=profile_data)
    def get_cost(self, samples_per_gpu: int, env_enable_offload: bool, is_collocated: bool) -> Optional[float]:
        if not env_enable_offload:
            return 0
        if is_collocated:
            # collocated configuration reduces the cost by half, as only one set of env needs to be initialized.
            return super().get_cost(samples_per_gpu) /2  
        else:
            return super().get_cost(samples_per_gpu)    