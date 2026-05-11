from abc import ABC, abstractmethod
from typing import List
from semantic_diff.core.probe_bank import ProbeDefinition

class AbstractDimension(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass
        
    @property
    @abstractmethod
    def display_name(self) -> str:
        pass
        
    @property
    @abstractmethod
    def description(self) -> str:
        pass
    
    @abstractmethod
    def get_probes(self) -> List[ProbeDefinition]:
        pass
    
    @abstractmethod
    def score(self, probe: ProbeDefinition, response: str) -> float:
        pass
