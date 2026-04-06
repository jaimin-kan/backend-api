INCDIR = -I.
DBG    = -g
OPT    = -O3
CPP    = g++
CFLAGS = -m64 $(DBG) $(OPT) $(INCDIR)
LINK   = -m64 -lm -static -static-libgcc -static-libstdc++

.cpp.o:
	$(CPP) $(CFLAGS) -c $< -o $@

all: segment

segment: segment.cpp segment-image.h segment-graph.h disjoint-set.h
	$(CPP) $(CFLAGS) -o segment segment.cpp $(LINK)

clean:
	/bin/rm -f segment *.o

clean-all: clean
	/bin/rm -f *~ 



