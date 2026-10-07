import atexit
import datetime
import logging
import os
import random
import subprocess
from pathlib import Path
from typing import Any, Union

import numpy as np
import open3d as o3d
import torch
import yaml
from tensorboard.backend.event_processing import event_accumulator
from torch.utils.collect_env import get_pretty_env_info
from torch.utils.tensorboard import SummaryWriter


class CustomLogger:
    def __init__(self, experiment_dir: Union[Path, str], enable_detail_log: bool = True, enbale_interface: bool = True
                 ) -> None:
        """
        Custom logger to record information.
        :param experiment_dir: path to the experiment directory.
        :param enable_detail_log: whether to enable detail logging.
        :param enbale_interface: whether to enable interface.
        """
        if not os.path.exists(experiment_dir):
            self.enable_log = self.enable_detail_log = False
            return

        self.enable_log = True
        self.enable_detail_log = enable_detail_log
        self.enable_interface = enbale_interface

        log_dir = experiment_dir.joinpath('log/')
        self.text_logger = self.create_text_logger(log_dir=log_dir)

        if self.enable_detail_log:
            tb_dir = experiment_dir.joinpath('tensorboard/')
            self.tensorboard = self.create_graphical_logger(log_dir=tb_dir)

    def info(self, msg: str, print_: bool = True, force_enable: bool = False) -> None:
        """
        Record information, only record when detailed logging is enabled.
        :param msg: message to be recorded.
        :param print_: whether to print the message.
        :param force_enable: whether to force enable logging.
        """
        if not self.enable_log or (not self.enable_detail_log and not force_enable):
            return
        self.text_logger.info(msg)
        if print_:
            print(msg)
    
    def warning(self, msg: str, print_: bool = True, force_enable: bool = False) -> None:
        """
        Record warning information, only record when detailed logging is enabled.
        :param msg: message to be recorded.
        :param print_: whether to print the message.
        :param force_enable: whether to force enable logging.
        """
        if not self.enable_log or (not self.enable_detail_log and not force_enable):
            return
        self.text_logger.warning(msg)
        if print_:
            print(msg)

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        """
        Wrapper to add scalar to tensorboard.
        :param tag: tag of the scalar.
        :param scalar_value: scalar value.
        :param global_step: global step.
        """
        if not self.enable_detail_log:
            return
        self.tensorboard.add_scalar(tag=tag, scalar_value=scalar_value, global_step=global_step)

    def add_scalars(self, main_tag: str, tag_scalar_dict: dict, global_step: int) -> None:
        """
        Wrapper to add scalar to tensorboard.
        :param main_tag: main tag of  scalars.
        :param tag_scalar_dict: dictionary of tag and scalar value.
        :param global_step: global step.
        """
        if not self.enable_detail_log:
            return
        self.tensorboard.add_scalars(main_tag=main_tag, tag_scalar_dict=tag_scalar_dict, global_step=global_step)

    def add_histogram(self, tag: str, values: float, global_step: int) -> None:
        """
        Wrapper to add histogram to tensorboard.
        :param tag: tag of the scalar.
        :param values: values.
        :param global_step: global step.
        """
        if not self.enable_detail_log:
            return
        self.tensorboard.add_histogram(tag=tag, values=values, global_step=global_step)

    def add_image(self, tag: str, img_tensor: torch.Tensor, global_step: int) -> None:
        """
        Wrapper to add image to tensorboard, only record when detailed logging is enabled.
        :param tag: tag of the image.
        :param img_tensor: image tensor.
        :param global_step: global step.
        """
        if not self.enable_detail_log:
            return
        self.tensorboard.add_image(tag=tag, img_tensor=img_tensor, global_step=global_step)

    @staticmethod
    def create_text_logger(log_dir: Path) -> logging.Logger:
        """
        Create logger to record information.
        :param log_dir: path to the log directory.
        """
        log_dir.mkdir(exist_ok=True)
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler = logging.FileHandler(str(log_dir) + '/log.txt')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        return logger

    def create_graphical_logger(self, log_dir: Path, port: int = 10241) -> SummaryWriter:
        """
        Create logger to record graphical information via tensorboard.
        :param log_dir: path to the log directory.
        :param port: tensorboard port.
        """
        log_dir.mkdir(exist_ok=True)
        logger = SummaryWriter(log_dir=str(log_dir), flush_secs=30)
        if self.enable_interface:
            self.start_tensorboard(log_dir=str(log_dir), port=port)
        return logger

    @staticmethod
    def start_tensorboard(log_dir: str, port: int) -> None:
        """
        Wrapper to start tensorboard and automatically shutdown when the program unexpectedly exits.
        :param log_dir: tensorboard log directory.
        :param port: tensorboard port.
        """
        cmd = f"tensorboard --logdir={log_dir} --port={port}  --bind_all"
        process = subprocess.Popen(cmd, shell=True)

        def cleanup():
            process.terminate()
            if os.name == 'nt':
                os.system(f'for /f "tokens=5" %a in (\'netstat -ano ^| findstr :{port}\') do if %a NEQ 0 (taskkill /F /PID %a)')
            else:
                os.system(f'pid=$(lsof -t -i:{port}); if [ $pid -ne 0 ]; then kill $pid; fi')
        atexit.register(cleanup)  # shutdown tensorboard when the program unexpectedly exits


def _coerce_override_value(current_value: Any, override_value: Any) -> Any:
    """Convert a command-line value to the type used by the configuration.

    Command-line overrides arrive as strings.  Calling ``bool("false")`` (the
    old behaviour) evaluates to ``True``, so booleans and null values need to
    be parsed explicitly.  Other values retain the previous type-preserving
    behaviour.
    """
    if not isinstance(override_value, str):
        return override_value

    if current_value is None:
        return yaml.safe_load(override_value)
    if isinstance(current_value, bool):
        normalized = override_value.strip().lower()
        if normalized in {'true', '1', 'yes', 'on'}:
            return True
        if normalized in {'false', '0', 'no', 'off'}:
            return False
        raise ValueError(
            f'Expected a boolean value, got {override_value!r}. '
            'Use true/false, 1/0, yes/no, or on/off.'
        )
    if isinstance(current_value, (list, tuple, dict)):
        parsed_value = yaml.safe_load(override_value)
        if not isinstance(parsed_value, type(current_value)):
            raise ValueError(
                f'Expected {type(current_value).__name__}, got '
                f'{type(parsed_value).__name__} for {override_value!r}'
            )
        return parsed_value
    return type(current_value)(override_value)


def _override_dotted_path(cfg: dict, override_path: str, override_value: Any) -> bool:
    """Override an exact dot-separated configuration path."""
    keys = override_path.split('.')
    target = cfg
    for key in keys[:-1]:
        if key not in target or not isinstance(target[key], dict):
            return False
        target = target[key]

    final_key = keys[-1]
    if final_key not in target:
        return False
    target[final_key] = _coerce_override_value(target[final_key], override_value)
    return True


def override_value_in_dict(cfg: dict, override_key: str, override_value: Any) -> bool:
    """
    Override value in the configuration dictionary.
    :param cfg: configuration dictionary.
    :param override_key: override key.
    :param override_value: override value.
    :return: whether the override is successful.
    """
    if '.' in override_key:
        return _override_dotted_path(cfg, override_key, override_value)

    # Backward compatibility: an unqualified key updates the first matching
    # key in depth-first insertion order, just as the original implementation.
    for key, value in cfg.items():
        if key == override_key:
            cfg[key] = _coerce_override_value(value, override_value)
            return True
        elif isinstance(value, dict):
            if override_value_in_dict(value, override_key, override_value):
                return True
    return False


def init(config_path: str, override_cfgs: dict) -> tuple:
    """
    Initialize configurations and logger.
    :param config_path: configuration yaml filepath
    :param override_cfgs: override configurations passed in command line
    :return configs: configurations dictionary.
    :return logger: logger.
    :return experiment_dir: path to the experiment directory.
    """
    with open(config_path, mode='r') as f:
        configs = yaml.load(f.read(), Loader=yaml.FullLoader)
    # override configurations
    for key, value in override_cfgs.items():
        override_state = override_value_in_dict(cfg=configs, override_key=key, override_value=value)
        assert override_state, f'Key {key} does not exist in the configuration file {config_path}'

    experiment_dir = Path(configs['training']['save_directory'])
    experiment_dir.mkdir(exist_ok=True)
    if configs['training'].get('experiment_name') is not None:
        experiment_dir = experiment_dir.joinpath(configs['training']['experiment_name'])
    else:
        experiment_dir = experiment_dir.joinpath(str(datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")))
    experiment_dir.mkdir(exist_ok=True)

    enable_detail_log = not configs['training'].get('disable_logging', False)
    enbale_interface = configs['training'].get('enable_interface', True)
    logger = CustomLogger(experiment_dir=experiment_dir, enable_detail_log=enable_detail_log,
                          enbale_interface=enbale_interface)

    # log environment information
    env_info = collect_env_info(configs=configs)
    logger.info(env_info, print_=False, force_enable=True)

    return configs, logger, experiment_dir


def collect_env_info(configs: dict) -> str:
    """
    Collect environment information.
    """
    env_info = '===================== Environment Information =====================\n\n'
    env_info += get_pretty_env_info()
    env_info += '\n\n\nThird-party Pip libraries:\n\n'
    env_info += os.popen('pip list').read()
    env_info += '\n\n===================== Current Branch ===================== \n\n'
    try:
        branches = os.popen('git branch').read().split('\n')
        env_info += [branch.lstrip('* ') for branch in branches if '*' in branch][0]
    except (IndexError, OSError):
        env_info += 'UNKNOWN'
    env_info += '\n\n===================== Configuration ===================== \n\n'
    env_info += yaml.dump(configs)
    return env_info


def setup_seed(seed: int) -> None:
    """
    Fix random seed for reproducibility.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    o3d.utility.random.seed(seed)


def print_parameters_status(model: torch.nn.Module, logger: CustomLogger) -> None:
    """
    Print the status of parameters in the model.
    :param model: the model to be printed.
    """
    trainable_params = []
    frozen_params = []
    
    # parameter classification
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_params.append((name, param.shape))
        else:
            frozen_params.append((name, param.shape))
    
    # print trainable parameters
    logger.info(f"===== trainable parameters ({len(trainable_params)}) =====")
    trainable_params_count = 0
    for name, shape in trainable_params:
        param_count = torch.prod(torch.tensor(shape)).item()
        trainable_params_count += param_count
        logger.info(f"{name}: {shape}, num of param: {param_count:,}")
    logger.info(f"Total trainable parameters: {trainable_params_count:,}")
    
    # print frozen parameters
    logger.info(f"\n===== frozen parameters ({len(frozen_params)}) =====")
    frozen_params_count = 0
    for name, shape in frozen_params:
        param_count = torch.prod(torch.tensor(shape)).item()
        frozen_params_count += param_count
        logger.info(f"{name}: {shape}, num of param: {param_count:,}")
    logger.info(f"Total frozen parameters: {frozen_params_count:,}")
    
    total_params = trainable_params_count + frozen_params_count
    logger.info("===== Statistics =====")
    logger.info(f"Total params: {total_params:,}")
    logger.info(f"Ratio of trainable params: {trainable_params_count/total_params:.2%}")
    logger.info(f"Ratio of frozen params: {frozen_params_count/total_params:.2%}")


def freeze_model(model: torch.nn.Module) -> None:
    """
    Freeze the parameters of the model.
    :param model: the model to be frozen.
    """
    for param in model.parameters():
        param.requires_grad = False
