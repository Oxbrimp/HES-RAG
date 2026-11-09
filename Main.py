import json
import argparse

# main.py --training -p [rag/hybrid]
# main.py --testing -p [rag/hybrid]

parser = argparse.ArgumentParser()

parser.add_argument('--training', action='store_true', help='Run Training')
parser.add_argument('--testing', action='store_true', help='Run Testing')
parser.add_argument('-p', '--pipeline', choices=['rag','hybrid'], required=True, help='Pipeline Type')



if __name__ == "__main__":
    args = parser.parse_args()

    if args.training == args.testing:
        parser.error("Please specify one of '--training' or 'testing'. Not Both.")

    if args.training:
        print("Training with %s" % [args.pipeline])
    elif args.testing: 
        print("Training with %s" % [args.pipeline])
    else:
        parser.error("Please Specify either '--training' or '--testing' please.")

    print("Hello World")