extern int x64_component(void);

int main(void) {
    return x64_component() == 0x1234 ? 57 : 2;
}
