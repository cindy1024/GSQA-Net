import argparse

from modules.cli import parse_overrides
from modules.tester import Tester
from modules.trainer_hybrid import TrainerHybrid

if __name__ == "__main__":
    parser = argparse.ArgumentParser('\nTrain and eval models. Override configurations by --key=value')
    parser.add_argument('--config', default='config/I-GSQA.yaml', type=str,
                        help='filepath of configuration files')
    args, override_cfgs = parser.parse_known_args()
    override_cfgs = parse_overrides(override_cfgs)

    # train the model
    trainer = TrainerHybrid(config_path=args.config, override_cfgs=override_cfgs)
    trainer.train()

    # test the model
    tester = Tester(trainer=trainer)
    tester.eval()
