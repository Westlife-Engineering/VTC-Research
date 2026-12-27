"""R123 and its clocks. Dispatch a variable LM length while keeping the earlier arms intact."""
from types import SimpleNamespace

from budget_online import ARMS,budget
from frontend import score
from online import Online
from route_arms import canonical


class BudgetOnline(Online):
    def request(self,host,rgb,product,arm):
        if arm not in ARMS:
            return super().request(host,rgb,product,arm)
        source=self.source[product,arm]
        assert source.policy==arm and self.k==192
        p,order,info=source.route(host,rgb,self.k)
        keep=canonical(order,p,info["steps"])
        return p,keep,info,score(host,p,keep)

    def describe(self,response,product,arm):
        if arm not in ARMS:
            return super().describe(response,product,arm)
        # Post-sync description uses the exact same Online validator with this
        # request's length. Never mutate the shared nominal k or any metadata.
        trace=response[2]
        k=budget(arm,trace["branch"])
        assert trace["steps"]==k and trace["tracks"]=={trace["action"]:k}
        view=SimpleNamespace(k=k,meta=self.meta)
        return Online.describe(view,response,product,arm)
