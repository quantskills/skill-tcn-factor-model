from .torch_models import create_tcn

SUPPORTED_MODELS = ('tcn',)

def create_model(name: str, input_dim: int, config: dict, seed: int):
    if name != 'tcn':
        raise ValueError('This Skill only supports tcn')
    return create_tcn(input_dim, config.get('model', config), seed)
