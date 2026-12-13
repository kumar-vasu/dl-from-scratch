class Solution:
    def groupAnagrams(self, strs: List[str]) -> List[List[str]]:
        
        table = {}
        result = []
        for i in range(len(strs)):
            temp = sorted(strs[i])
            temp = "".join(temp)
            if temp in table:
                table[temp].append(i)
            else:
                table[temp] = [i]
        
        for i in table.keys():
            #print(i)
            temp2 = []
            for j in table[i]:
                temp2.append(strs[j])
            result.append(temp2)
            
        return result
        