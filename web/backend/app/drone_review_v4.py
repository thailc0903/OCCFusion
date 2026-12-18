"""Only exact structured observations can be corroborated. Prose remains hypothetical."""
import json
from hashlib import sha256


def evidence(frame,report,claims=()):
    flags = dict((frame.get('audit') or {}).get('flags',{}))
    flags['flicker'] = frame.get('flicker')
    source = (frame.get('audit') or {}).get('us')
    notes = []
    for claim in claims:
        key = claim['guard']
        value = flags.get(key)
        stamp = frame['us'] if key=='flicker' else source
        verified = (key in ('ray','gravity','box_occ_radar','kinematics','drift','unsupported','flicker')
                    and type(value) is int and value>0 and type(claim.get('count')) is int
                    and claim['count']==value and stamp is not None and claim.get('us')==stamp)
        notes.append(dict(guard=key,observation='verified_by_physics_guard' if verified else 'unverified_hypothesis',
                          hypothesis=str(claim.get('hypothesis',''))[:500],causality='unverified_hypothesis'))
    body = json.loads(report)
    if body.get('downstream_allowed') is not False or body.get('analysis_only_no_vehicle_control') is not True:
        raise ValueError('Expected offline review only')
    body.update(report_sha256=sha256(report).hexdigest(),claims=notes,
                drone=dict(us=frame['us'],guards=flags,tier_jsd=frame.get('tier_jsd'),
                           coverage_pct=frame.get('coverage_pct'),audit_us=source))
    return body
