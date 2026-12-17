# pnnx 的 Protobuf 构建问题

ncnn 主工程及其工具不需要 protobuf。以下说明适用于单独构建 pnnx 并启用 Caffe 支持时遇到的问题。

## 问题分析

protobuf 有关的报错，一般都是两个原因：

1. 需要的 pb 没安装/`FindProtobuf.cmake`不存在，最终 `find_package` 失败
2. 系统不止一套 pb，导致 bin/lib/include 三者不匹配

pnnx 的 Caffe 导入和 ONNX 导出共用同一套 protobuf。CMake 找到兼容的 protobuf 后，会输出 `Building with caffe2pnnx` 和 `Building with onnx-zero`。ONNX 导入还需要 ONNX Runtime。

## （推荐）通用处理办法

1. 下载并编译 protobuf，以 3.20.0 版本为例

```bash
$ wget https://github.com/protocolbuffers/protobuf/releases/download/v3.20.0/protobuf-cpp-3.20.0.tar.gz
$ tar xvf protobuf-cpp-3.20.0.tar.gz
$ cd protobuf-3.20.0/
$ ./configure --prefix=/path/to/install
$ make && make install
```
2. 从 ncnn 仓库根目录配置 pnnx，让 CMake 使用同一安装目录中的头文件、库和编译器。

```bash
cmake -S tools/pnnx -B build-pnnx \
    -DCMAKE_PREFIX_PATH=/path/to/install \
    -DProtobuf_PROTOC_EXECUTABLE=/path/to/install/bin/protoc
cmake --build build-pnnx
```

## （不推荐）自己改环境变量

### 一、遇到 `Protobuf not found`

是因为 protobuf 未安装或环境变量未设置

1. 安装 protobuf

Ubuntu 系统尝试以下命令
```bash
$ sudo apt-get install libprotobuf-dev protobuf-compiler
```

CentOS 尝试
```bash
$ sudo yum install protobuf-devel.x86_64 protobuf-compiler.x86_64
```

2. 然后设置 C++ 环境

在 LD_LIBRARY_PATH 增加参数

```bash
$ export LD_LIBRARY_PATH=${YOUR_PROTOBUF_LIB_PATH}:$LD_LIBRARY_PATH
```

### 二、遇到 protoc 和 protobuf.so 版本不匹配

1. 先看 protoc 需要的 so 版本号
```bash
$ ldd `whereis protoc| awk '{print $2}'` | grep libprotobuf.so
```

例如是 libprotobuf.so.10

2. 然后搜这个文件所在的路径
```bash
$ cd / && find . -type f | grep libprotobuf.so.10
```

假设在`/home/user/mydir`

3. 设置 protobuf.so 的搜索目录
```bash
$ export LD_LIBRARY_PATH=/home/user/mydir:$LD_LIBRARY_PATH
```

### 三、行走江湖必备
关于环境变量设置、工具和技巧，强烈建议学习下 https://missing.csail.mit.edu/ 
