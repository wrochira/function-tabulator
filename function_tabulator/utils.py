import hashlib
import pickle
from typing import Any, Dict


def hash_parameters(**params: Any) -> str:
    """Generate a hash for any combination of parameters."""
    # Sort parameters by key to ensure consistent hashing
    sorted_params: Dict[str, Any] = dict(sorted(params.items()))
    return hashlib.sha256(pickle.dumps(sorted_params)).hexdigest()
