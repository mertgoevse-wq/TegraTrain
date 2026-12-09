.DEFAULT_GOAL := all

export PATH := $(DEVKITPRO)/tools/bin:$(PATH)
APP_TITLE := SwitchTrain NX
APP_AUTHOR := mertgoevse-wq
APP_VERSION := 0.2.0
include $(DEVKITPRO)/libnx/switch_rules

TARGET := SwitchTrainNX
BUILD := build
ROMFS := $(BUILD)/romfs
ICON := ../assets/icon.jpg
ARCH := -march=armv8-a+crc+crypto -mtune=cortex-a57 -mtp=soft -fPIE
CPPFLAGS := -I../include -isystem $(LIBNX)/include -isystem $(PORTLIBS)/include -D__SWITCH__ -DSTNX_VERSION=\"$(APP_VERSION)\"
CXXFLAGS := $(ARCH) -std=c++17 -O2 -g -Wall -Wextra -Wpedantic -Werror -ffunction-sections -fdata-sections
LDFLAGS := $(ARCH) -specs=$(LIBNX)/switch.specs -Wl,--gc-sections

OBJECTS := $(BUILD)/main.o $(BUILD)/device_checks.o $(BUILD)/train.o $(BUILD)/checkpoint.o $(BUILD)/dataset.o $(BUILD)/deko.o

.PHONY: all clean
all: $(TARGET).nro

$(BUILD)/main.o: source/main.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/device_checks.o: source/device_checks.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/%.o: ../src/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/$(TARGET).elf: $(OBJECTS)
	$(CXX) $(LDFLAGS) $^ -L$(LIBNX)/lib -ldeko3d -lnx -o $@

$(BUILD)/$(TARGET).nacp: Makefile
	@mkdir -p $(@D)
	nacptool --create "$(APP_TITLE)" "$(APP_AUTHOR)" "$(APP_VERSION)" $@

$(ROMFS)/linear.dksh: ../shaders/linear.comp
	@mkdir -p $(@D)
	uam -s comp -o $@ $<

$(TARGET).nro: $(BUILD)/$(TARGET).elf $(BUILD)/$(TARGET).nacp $(ROMFS)/linear.dksh $(ICON)
	elf2nro $< $@ --icon=$(ICON) --nacp=$(BUILD)/$(TARGET).nacp --romfsdir=$(ROMFS)

clean:
	rm -f $(TARGET).nro $(OBJECTS) $(OBJECTS:.o=.d) $(ROMFS)/linear.dksh $(BUILD)/$(TARGET).elf $(BUILD)/$(TARGET).nacp

-include $(OBJECTS:.o=.d)
