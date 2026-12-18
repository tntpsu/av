"""An explicit future own-intention policy for signal-only development."""
from dataclasses import dataclass
import math

def finite(value):
    return type(value) in (int,float) and math.isfinite(value)

@dataclass(frozen=True)
class KeepSignalProgram:
    lane_count: int
    physical_lane: int
    target_lane: int
    events: tuple[tuple[float,int], ...]
    end_time_s: float

    def __post_init__(self):
        self._validate(4)

    def _validate(self, count):
        if (type(self.lane_count) is not int or self.lane_count<2
            or type(self.physical_lane) is not int or not 0<=self.physical_lane<self.lane_count
            or type(self.target_lane) is not int or not 0<=self.target_lane<self.lane_count
            or abs(self.target_lane-self.physical_lane)!=1):
            raise ValueError('Explicit adjacent signal-only lane geometry required')
        if not finite(self.end_time_s) or self.end_time_s<=0 or type(self.events) is not tuple or len(self.events)!=count:
            raise ValueError('Explicit bounded complete signal schedule required')
        previous=0.
        for i,event in enumerate(self.events):
            if (type(event) is not tuple or len(event)!=2 or not finite(event[0])
                or not previous<event[0]<self.end_time_s or type(event[1]) is not int
                or event[1]!=(self.target_lane if i%2==0 else -1)):
                raise ValueError('Strictly ordered actual-command signal program required')
            previous=event[0]

    @classmethod
    def parse(cls,value):
        if type(value) is not dict or set(value)!={'lane_count','physical_lane','target_lane','events','end_time_s'}:
            raise ValueError('Explicit signal-only program fields required')
        if type(value['events']) is not list or any(type(e) is not list for e in value['events']):
            raise ValueError('Explicit signal program event array required')
        return cls(**dict(value,events=tuple(tuple(e) for e in value['events'])))

    def target_at(self,time_s):
        if not finite(time_s) or time_s<0:raise ValueError('Finite native program time required')
        target=-1
        for when,lane in self.events:
            if time_s<when:break
            target=lane
        return target if time_s<self.end_time_s else -1

    def intervals(self,start,end):
        if not finite(start) or not finite(end) or not 0<=start<end:
            raise ValueError('Finite increasing prediction interval required')
        boundaries=[start]+[t for t,_ in self.events if start<t<end]+[end]
        return tuple((self.target_at(a),b-a) for a,b in zip(boundaries,boundaries[1:]))


@dataclass(frozen=True)
class DepartureSignalProgram(KeepSignalProgram):
    """Known start/expiry while an experiment has selected no departure yet."""
    def __post_init__(self):
        self._validate(2)
