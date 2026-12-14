class Solution:
    def rob(self, nums: list[int]) -> int:
        
        prev1 = 0

        prev2 = nums[0]

        for i in range(1, len(nums)):
            curr = max(prev1 + nums[i], prev2)
            prev1 = prev2
            prev2 = curr

        return prev2