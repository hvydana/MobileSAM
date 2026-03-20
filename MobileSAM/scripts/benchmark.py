import os
import time
import numpy as np
import onnxruntime as ort
import argparse
import json


# Generate dummy inputs for the ONNX model based on the model's metadata
def generate_dummy_inputs(session):
    dummy_inputs = {}
    for inp in session.get_inputs():
        shape = [dim if isinstance(dim, int) and dim > 0 else batch_size for dim in inp.shape]
        print(inp.type)

        # Pick dtype
        dtype = np.float32  # default
        if inp.type == "tensor(int64)":
            dtype = np.int64
        elif inp.type == "tensor(int32)":
            dtype = np.int32
        elif inp.type == "tensor(float16)":
            dtype = np.float16
        elif inp.type == "tensor(float32)":
            dtype = np.float32
        elif inp.type == "tensor(bool)":
            dtype = np.bool_
        
        print(dtype)

        dummy_inputs[inp.name] = np.random.randn(*shape).astype(dtype)
    return dummy_inputs


def benchmark_inference(args):

    # Configure ONNX Runtime session options
    so = ort.SessionOptions()
    so.log_severity_level = 0
    so.log_verbosity_level = 1

    # Extract model
    model_path=args.model
    model=model_path.split("/")[-1]
    inference=args.iterations
    model_file_parent_dir="".join(model_path.split("/")[:-2])
    print(model_file_parent_dir)
    provider_options={
       
    }
    
    # Enable auto quantization modes
    if args.autoquant==1:
        if args.quant_datatype=='int8':
            provider_options={"migraphx_int8_enable":1,"migraphx_int8_use_native_calibration_table":1}
        elif args.quant_datatype=='fp16':
            provider_options["migraphx_fp16_enable"]=1
        elif args.quant_datatype=="bf16":
            provider_options["migraphx_bf16_enable"]=1
    
    # Specify execution provider
    provider=[("MIGraphXExecutionProvider",provider_options)]

    
    session = ort.InferenceSession(model_path, sess_options=so,providers=provider)

    # Dump model operator mapping 
    os.environ["ORT_MIGRAPHX_DUMP_MODEL_OPS"]="1"

    # Generate dummy input
    dummy_input = generate_dummy_inputs(session)

    # Warm-up
    for _ in range(5):
        session.run(None, dummy_input)

    # Benchmark loop
    start = time.time()
    for _ in range(inference):
        session.run(None, dummy_input)
    end = time.time()

    #Compute benchmark statistics
    total_time = end - start
    avg_latency = (total_time / inference) * 1000  # ms
    throughput = inference / total_time            # inferences/sec

    output_filename = f"benchmark_results.json"
    if os.path.exists(output_filename):
        with open(output_filename, "r") as f:
            summary=json.load(f)
    else:
        summary={}
    
    if args.autoquant==1:
        model=model+"_"+args.quant_datatype

    # Save results
    summary[model]={
        "provider":provider,
        "inference":inference,
        "total_time":total_time,
        "avg_latency":avg_latency,
        "throughput":throughput
    }

    # Write benchmark results
    with open(output_filename, "w") as f:
        json.dump(summary, f, indent=2)


    # Print summary
    print(f"Model: {model}")
    print(f"Provider: {summary[model]['provider']}")
    print(f"Ran {summary[model]['inference']} inferences")
    print(f"Total time: {summary[model]['total_time']:.4f} sec")
    print(f"Average latency: {summary[model]['avg_latency']:.2f} ms")
    print(f"Throughput: {summary[model]['throughput']:.2f} inferences/sec\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",type=str)
    parser.add_argument("--autoquant",type=int,default=0)
    parser.add_argument("--quant_datatype",type=str)
    parser.add_argument("-n","--iterations",type=int,default=10)
    args = parser.parse_args()

    # Perform benchmark
    benchmark_inference(args)
