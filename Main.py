import json
import argparse


from structure.src.rag_pipeline import RagPipeline

# main.py --training -p [rag/hybrid]
# main.py --testing -p [rag/hybrid]

parser = argparse.ArgumentParser()

parser.add_argument('--training', action='store_true', help='Run Training')
parser.add_argument('--testing', action='store_true', help='Run Testing')
parser.add_argument('-p', '--pipeline', choices=['rag','hybrid'], required=True, help='Pipeline Type')



def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--training', action='store_true', help='Run Training')
    parser.add_argument('--testing', action='store_true', help='Run Testing')
    parser.add_argument('-p', '--pipeline', choices=['rag','hybrid'], required=True, help='Pipeline Type')
    
    args = parser.parse_args()

    if args.training == args.testing:
        parser.error("Please specify one of '--training' or 'testing'. Not Both.")

    # Pipeline selection
    pipelines = {
        'rag' : RagPipeline,
        # 'hybrid' : HybridPipeline
    }

    if args.pipeline not in pipelines:
        parser.error(f" Pipeline '{args.pipeline}' spelling mismatch")
    
    pipeline = pipelines[args.pipeline]()


    if args.training:
        print("Training with %s" % [args.pipeline])
        pipeline.train()
    elif args.testing: 
        print("Training with %s" % [args.pipeline])
        pipeline.test()
    else:
        parser.error("Please Specify either '--training' or '--testing' please.")

    print("-#-#-#- Main Execution Initial Finished -#-#-#-")


if __name__ == "__main__":
    main()
