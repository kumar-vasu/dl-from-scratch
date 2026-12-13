class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        
        indices = {}

        for idx in range(len(nums)):
            if not nums[idx] in indices:
                indices[nums[idx]] = []
            indices[nums[idx]].append(idx)

        for idx in range(len(nums)):
            if target - nums[idx] in indices:
                idx2 = indices[target - nums[idx]]
                if target == 2*nums[idx]:
                    if len(idx2) >= 2:
                    
                        idx2 = idx2[:2]
                        return [idx2[0], idx2[1]]
                    else:
                        continue
                else:
                    return [idx, idx2[0]]