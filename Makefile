CXX := clang++
FFMPEG_PREFIX := $(shell brew --prefix ffmpeg)
X264_PREFIX := $(shell brew --prefix x264)

CXXFLAGS := -O3 -mcpu=native -std=c++20 -fobjc-arc \
	-I$(FFMPEG_PREFIX)/include -I$(X264_PREFIX)/include
LDFLAGS := -L$(FFMPEG_PREFIX)/lib -L$(X264_PREFIX)/lib \
	-Wl,-rpath,$(FFMPEG_PREFIX)/lib -Wl,-rpath,$(X264_PREFIX)/lib \
	-lavformat -lavcodec -lavutil -lx264 \
	-framework Foundation -framework VideoToolbox -framework CoreMedia \
	-framework CoreVideo -framework Metal

all: ffturbo

ffturbo: src/ffturbo.mm
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f ffturbo

.PHONY: all clean
