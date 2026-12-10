CXX := clang++
PREFIX ?= $(shell brew --prefix 2>/dev/null || echo /usr/local)
FFMPEG_PREFIX := $(shell brew --prefix ffmpeg)
X264_PREFIX := $(shell brew --prefix x264)

CXXFLAGS := -O3 -mcpu=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
	-I$(FFMPEG_PREFIX)/include -I$(X264_PREFIX)/include
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
LDFLAGS := -L$(FFMPEG_PREFIX)/lib -L$(X264_PREFIX)/lib \
	-Wl,-rpath,$(FFMPEG_PREFIX)/lib -Wl,-rpath,$(X264_PREFIX)/lib \
	-lavformat -lavcodec -lavutil -lswscale -lswresample -lx264 \
	-framework Foundation -framework VideoToolbox -framework CoreMedia \
	-framework CoreVideo -framework Metal

OBJS := build/cli.o build/muxer.o build/scaler.o build/decoder.o build/encoder.o build/main.o

all: ffturbo

ffturbo: $(OBJS)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)

build/%.o: src/%.cpp src/types.hpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/%.o: src/%.mm src/types.hpp src/scaler.hpp | build
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

build:
	mkdir -p build

test: ffturbo
	./tests/verify.sh ./ffturbo

install: ffturbo
	install -d $(PREFIX)/bin
	install -m 755 ffturbo $(PREFIX)/bin/ffturbo

install-skills:
	mkdir -p $(HOME)/.agents/skills
	for d in $(CURDIR)/.agents/skills/*; do ln -sfn "$$d" "$(HOME)/.agents/skills/$$(basename "$$d")"; done

clean:
	rm -rf build ffturbo

.PHONY: all test install install-skills clean
