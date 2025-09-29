import numpy as np
class Max_HyperVolume:
    def __init__(self, object_number):
        '''目标数目'''
        self.__object_number = object_number
    def non_dominated_sort(self, solutions):
        '''非支配排序，返回非支配解集'''
        solutions = np.array(solutions)
        dominated = np.zeros(len(solutions), dtype=bool)
        fronts = []
        # 对每个解与其他解进行比较，判断支配关系
        for i, sol in enumerate(solutions):
            for j, other in enumerate(solutions):
                if i != j:
                    # 判断sol是否支配other
                    if np.all(sol >= other) and np.any(sol > other):
                        dominated[j] = True
        # 获取非支配解集
        non_dominated_solutions = solutions[~dominated]
        fronts.append(non_dominated_solutions)
        return fronts
    def get_hyperVolume(self, solutions, refer_point=[0, 0]):
        '''
        计算超体积值
        :param solutions: list, 非支配解集，是解的目标函数值列表，形式如：[[object1, object2], [object1, object2], ...]
        :param refer_point: list, 参考点，要被solutions内所有点支配，默认为[0, 0]
        '''
        refer_point = np.array(refer_point)
        # 获取非支配解集
        fronts = self.non_dominated_sort(solutions)
        # 获取非支配解集中的解
        solutions = fronts[0]
        # 按照目标降序排序（最大化问题）
        solutions = solutions[solutions[:, 0].argsort(kind="mergesort")[::-1]]
        # 计算超体积
        volume = 0
        for sol in solutions:
            # 计算与参考点的体积贡献
            volume_contribution = np.abs(np.prod(sol - refer_point))
            volume += volume_contribution  # 计算每个解的贡献
            refer_point = sol  # 更新参考点为当前解
        return volume