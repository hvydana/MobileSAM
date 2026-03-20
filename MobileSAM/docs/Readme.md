## MOBILE SAM 
    This document provides instructions to export and benchmark MobileSAM model using ROCm based inference tools

#### PRE-REQUISITES

* **HARDWARE SPECIFIATIONS**
    * Device                 : **Strix Halo** AMD RYZEN AI MAX+ 395 w/ Radeon 8060S (gfx1151)​
    * Operating System       :  Ubuntu 24.04.3 LTS
    * Linux kernel version   :  6.17.0-14-generic

* **SOFTWARE REQUIREMENTS**
    * ROCm version           : 7.2.0
    * MIGraphX version       :  2.15.0

    **Note** : Use the steps provided in [SETUP](#setup) to use the pre-built docker image, to meet the requirements 
    
------------------------------------------------------------------------

#### SETUP
* Pull the pre-built docker image
```
docker pull rocm/onnxruntime:rocm7.2_ub24.04_ort1.23_torch2.9.1
```

* Create a container with the pulled docker image
```
docker run -it --network=host --group-add=video --ipc=host --cap-add=SYS_PTRACE --security-opt seccomp=unconfined --name mgx --device /dev/kfd --device /dev/dri -v <mount/directory>:/Foundational_models rocm/onnxruntime:rocm7.2_ub24.04_ort1.23_torch2.9.1  bash
```

# needed tis command 
- apt-get update && apt-get install -y git

* Create a folder named mobile_sam
```
cd Foundational_models
mkdir mobile_sam && cd mobile_sam
```
----------------------------------------------------------------
**NOTE** : Perform the following operations outside the docker container
* Create python environment
```
python -m venv mobile_sam_env
source mobile_sam_env/bin/activate
```

* Clone the MobileSAM github repository outside the docker container
```
git clone https://github.com/ChaoningZhang/MobileSAM.git
```

* Install MobileSAM inside the docker container
``` 
cd MobileSAM
pip install -e .
```

### You need to clone the git repo from MCW and copy inside coder (docker cp ~/Work/sprint-4/MobileSAM/MobileSAM mgx:/Foundational_models/mobile_sam/ ) 

* Place and install the requirements file
```
pip install -r requirements.txt
```
------------------------------------------------------------------------

#### ONNX EXPORT

* Place the onnx_export.py file into the cloned MobileSAM folder

* Run the script to export the model:

```
python onnx_export.py 
```

------------------------------------------------------------------------

#### EVALUATION

* **Dataset used** : SA-1B dataset , Download if from [here](https://ai.meta.com/datasets/segment-anything/)

* The dataset is comprised of 11M images and 1.1B masks, since it's too large, try to extract a subset of 10 images and their corressponding json files which holds the mask properties

* Sample used : First 10 images from SA-1B dataset

* Execute the following steps

    * Place the sa1b_1-10 folder into cloned MobileSAM directory
    * Place img_acc_onnx.py into cloned MobileSAM directory
    * Execute the following command
    ```
    python evaluate_onnx.py --onnx_path /path/to/onnx/model --input_dir /path/to/sa_1-10 --output_dir /path/to/resultant/masks
    ```

    * Observed mIoU score : 0.57 mIoU

------------------------------------------------------------------------


#### BENCHMARK

Perform the benchmarking process inside the docker container, Refer [SETUP](#setup) for using pre-built docker image

* **MIGraphX-driver**
    * Faced the following error, while performing inference using MIGraphX-driver

    ```
    Error fuse_pointwise: /longer_pathname_so_that_rpms_can_support_packaging_the_debug_info_for_all_os_profiles/src/AMDMIGraphX/src/shape.cpp:163: elements: SHAPE: elements() called on dynamic shape
    Dump: "/tmp/migraphx/fuse_pointwise451276862867220.mxr"
    Error fuse_pointwise_reduce: /longer_pathname_so_that_rpms_can_support_packaging_the_debug_info_for_all_os_profiles/src/AMDMIGraphX/src/shape.cpp:163: elements: SHAPE: elements() called on dynamic shape
    Dump: "/tmp/migraphx/fuse_pointwise_reduce451277097025544.mxr"
    terminate called after throwing an instance of 'migraphx::version_2_15_0::exception'
    what():  /longer_pathname_so_that_rpms_can_support_packaging_the_debug_info_for_all_os_profiles/src/AMDMIGraphX/src/shape.cpp:163: elements: SHAPE: elements() called on dynamic shape
    ```

    * **Approach** :  Modified the forward() method of mobile sam onnx wrapper to hard code 'orig_im_size'  node as constant instead of a dynamic input

    * Navigate to the following directory
    ```
    cd /Foundational_models/mobile_sam/MobileSAM/mobile_sam/utils
    ```

    * Make the following changes in the script **onnx.py**
        * Remove line no.115
        * Add this line in line no.117
        ```
        orig_im_size = torch.tensor([1500, 2250], dtype=image_embeddings.dtype, device=image_embeddings.device,)
        ```
    * Navigate to the directory , place and execute the onnx_export_static.py 
    ```
    cd /Foundational_models/mobile_sam/MobileSAM/
    python onnx_export_static.py
    ```

    * An accuracy drop of 0.16 (mIoU) is observed while hardcoding **orig_im_size** as constant
    * To verify this, perform the following stps outside docker container
        * Place evaluate_onnx_const.py into clone MobileSAM directory
        * Execute the following command
        ```
        python evaluate_onnx_const.py --onnx_path /path/to/onnx/model --input_dir /path/to/sa_1-10 --output_dir /path/to/resultant/masks
        ```

        * Observed mIoU score : 0.41 mIoU

    * Execute the command to benchmark MobileSAM
        * To benchmark fp32 model,
        ```
        migraphx-driver perf --onnx <docker/path/to/model/> -n 100 
        ```

        * To benchmark quantized model,
        ```
        migraphx-driver perf --onnx <docker/path/to/model/> -n 100 --<data_type/int8/fp16/bf16>
        ```

    * **OUTPUT**
    
    | Inference bit precison | Throughput(inferences/sec) | Latency(ms) |
    | :--: | :--: | :--: |
    | int8 | 360.373 | 2.77491 |
    | fp16 | 569.423 | 1.75616 |
    | bf16 | 537.523 | 1.86038 |
    | fp32 | 313.953 | 3.18519 |
    
------------------------------------------------------------------------



* **MIGraphXEP + ONNXRuntime**
    * Create a directory named migraphx_ep and place the benchmark.py script in the folder
    ```
    cd Foundational_models && mkdir migraphx_ep
    ```

    * Execute benchmark.py using the following command
        * To benchmark fp32 model, 
        ```
        python benchmark.py --model </docker/path/to/model> -n 100
        ```

        * To benchmark quantized model,
        ```
        python benchmark.py --model </docker/path/to/model> -n 100 --autoquant 1 --quant_datatype <data_type/int8/fp16/bf16>
        ``` 

    * **OUTPUT**

        * Results obtained for onnx with 'orig_im_size' node as constant

        | Inference bit precison | Throughput(inferences/sec) | Latency(ms) |
        | :--: | :--: | :--: |
        | int8 | 278.32 | 3.59 |
        | fp16 | 461.82 | 2.17 |
        | bf16 | 439.77 | 2.27 |
        | fp32 | 268.06 | 3.73 |

        * Results obtained for onnx (direct export)

        | Inference bit precison | Throughput(inferences/sec) | Latency(ms) |
        | :--: | :--: | :--: |
        | int8 | 182.67 | 5.47 |
        | fp16 | 228.61 | 4.37 |
        | bf16 | 216.53 | 4.62 |
        | fp32 | 165.81 | 6.03 |



------------------------------------------------------------------------
