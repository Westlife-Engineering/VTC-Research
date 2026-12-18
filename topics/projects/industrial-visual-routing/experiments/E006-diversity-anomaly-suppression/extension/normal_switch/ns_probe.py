"""P53 on P47 historical lanes at the observed fixed thresholds."""
import ns_grid as u
import cc_probe as prior

CUBE_CASES=()
aligned=prior.aligned
cube_count=prior.cube_count
cube_proofs=prior.cube_proofs
prior_count=u.bind(prior.prior_count,dict(vars(prior),u=u))


class Witness(prior.Witness):
    __call__=u.bind(prior.Witness.__call__,dict(vars(prior),u=u))
