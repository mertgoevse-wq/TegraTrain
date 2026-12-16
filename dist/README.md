# SwitchTrain NX

![SwitchTrain NX banner showing a Switch and an illustrated training curve](assets/brand/readme-banner.png)

[Deutsch](USER_GUIDE_DE.md) · [Build](BUILD.md) · [Test report](TEST_REPORT.md) · [Training support](TRAINING_SUPPORT.md)

SwitchTrain NX is a native, offline model training studio for Nintendo Switch V1 running Atmosphère and Horizon OS. Start with the built-in corpus or import UTF-8 text from the SD card. Train a small causal decoder, save its optimizer and dataset position, and generate text from a prompt on the console.

## Install

Extract `SwitchTrainNX-SD-Package.zip` to the root of the microSD card or copy the NRO to `switch/SwitchTrainNX/SwitchTrainNX.nro`. Launch **SwitchTrain NX** from hbmenu. English is the default. Choose **Deutsch** in the studio to switch languages.

Choose **CPU self-test** to run a short, controlled training test, then **Start / Resume** to train the bundled demo. Use **Save** and **Load** to continue a session. **Generate text** opens the console keyboard. The default backend is FP32 CPU. GPU compute is an experimental toggle that runs a forward and backward parity test before use.

Open **Model details** and press **Y** for the approximately 100,000-parameter Nano preset or **X** to set the context, width, attention heads, FFN width, layer count and seed. After training or loading a native base, choose **Enter LoRA** to train a rank-4 output adapter. Save the base before changing its weights to keep the corresponding adapter loadable.

## Training data and checkpoints

Place a UTF-8 text file at `switch/SwitchTrainNX/datasets/train.txt` on the SD card. **Import TXT** checks the file and keeps a trailing window for validation. The app keeps separate checkpoint slots for the bundled and imported corpora. The native `.stnx` checkpoint includes weights, optimizer state and training cursor. Keep the corresponding dataset file to continue its session.

See the training support matrix for native LoRA, model formats and architecture compatibility. The interface follows the graphite and cyan styling of the author's TegraNova project. The banner's curve is an illustration. The studio chart plots measured loss. [Training support](TRAINING_SUPPORT.md) · [TegraNova](https://github.com/mertgoevse-wq/TegraNova)

## Verification

Host training, numerical gradient checks, checkpoint recovery and NRO structure checks are recorded in the test report. Physical Switch boot and GPU execution are pending. [Test report](TEST_REPORT.md) · [Hardware support](HARDWARE_SUPPORT.md) · [Third-party notices](licenses/README.md)
